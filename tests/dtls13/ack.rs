//! ACKs must stop retransmission even when they name an earlier transmission.

#![cfg(feature = "rcgen")]

use std::sync::Arc;
use std::time::{Duration, Instant};

use dimpl::certificate::generate_self_signed_certificate;
use dimpl::{Config, ConfigBuilder, Dtls, ProtocolVersion};

use crate::common::{DrainedOutputs, drain_outputs};

fn handshake_with_held_final_ack(
    auto: bool,
    builder: ConfigBuilder,
) -> (Dtls, Dtls, Instant, Vec<Vec<u8>>) {
    handshake_with_server_data(auto, builder, &[])
}

fn handshake_with_server_data(
    auto: bool,
    builder: ConfigBuilder,
    data: &[Vec<u8>],
) -> (Dtls, Dtls, Instant, Vec<Vec<u8>>) {
    let (mut client, mut server, now) = new_pair(auto, builder);
    for payload in data {
        assert_eq!(
            server.send_application_data(payload).expect("buffer data"),
            payload.len()
        );
        assert!(drain_outputs(&mut server).packets.is_empty());
    }
    let flight = connect_client(&mut client, &mut server, now);
    for packet in flight.packets {
        server.handle_packet(&packet).expect("server packet");
        let output = drain_outputs(&mut server);
        if output.connected {
            assert_eq!(client.protocol_version(), Some(ProtocolVersion::DTLS1_3));
            assert_eq!(server.protocol_version(), Some(ProtocolVersion::DTLS1_3));
            assert!(!output.packets.is_empty(), "server must send its final ACK");
            client.handle_timeout(now).expect("arm final-flight timer");
            assert!(drain_outputs(&mut client).packets.is_empty());
            return (client, server, now, output.packets);
        }
    }
    panic!("server did not connect");
}

fn new_pair(auto: bool, builder: ConfigBuilder) -> (Dtls, Dtls, Instant) {
    let now = Instant::now();
    // Keep the separate overall-handshake deadline beyond the observation window.
    let config = Arc::new(
        builder
            .handshake_timeout(Duration::from_secs(300))
            .dangerously_set_rng_seed(172)
            .build()
            .expect("build config"),
    );
    let new = if auto { Dtls::new_auto } else { Dtls::new_13 };
    let mut client = new(
        config.clone(),
        generate_self_signed_certificate().expect("client certificate"),
        now,
    );
    let server = new(
        config,
        generate_self_signed_certificate().expect("server certificate"),
        now,
    );
    client.set_active(true);
    (client, server, now)
}

fn connect_client(client: &mut Dtls, server: &mut Dtls, now: Instant) -> DrainedOutputs {
    server.handle_timeout(now).expect("start server");
    assert!(drain_outputs(server).packets.is_empty());
    client.handle_timeout(now).expect("start client");
    let mut to_server = drain_outputs(client).packets;
    for _ in 0..10 {
        for packet in accept_packets(server, std::mem::take(&mut to_server)) {
            client.handle_packet(&packet).expect("client packet");
            let mut output = drain_outputs(client);
            to_server.extend(output.packets);
            if output.connected {
                output.packets = to_server;
                return output;
            }
        }
    }
    panic!("handshake did not complete");
}

fn accept_packets(endpoint: &mut Dtls, packets: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    let mut replies = Vec::new();
    for packet in packets {
        endpoint.handle_packet(&packet).expect("accept packet");
        replies.extend(drain_outputs(endpoint).packets);
    }
    replies
}

fn assert_connection_survives(client: &mut Dtls, server: &mut Dtls, base: Instant) {
    for second in 8..=120 {
        let now = base + Duration::from_secs(second);
        client
            .handle_timeout(now)
            .expect("client must stay connected");
        assert!(
            drain_outputs(client).packets.is_empty(),
            "ACKed final flight must not be retransmitted at {second}s"
        );
        server
            .handle_timeout(now)
            .expect("server must stay connected");
        assert!(drain_outputs(server).packets.is_empty());
    }

    assert_application_data(client, server);
    assert_application_data(server, client);
}

fn retransmit_final_flight(client: &mut Dtls, now: Instant) -> Vec<Vec<u8>> {
    let mut retransmission = Vec::new();
    for second in [2, 7] {
        client
            .handle_timeout(now + Duration::from_secs(second))
            .expect("retransmit final flight");
        retransmission = drain_outputs(client).packets;
        assert!(
            !retransmission.is_empty(),
            "final flight must be retransmitted"
        );
    }
    retransmission
}

fn assert_application_data(sender: &mut Dtls, receiver: &mut Dtls) {
    sender
        .send_application_data(b"after ACK")
        .expect("send data");
    let packets = drain_outputs(sender).packets;
    let mut received = Vec::new();
    for packet in packets {
        receiver.handle_packet(&packet).expect("receive data");
        received.extend(drain_outputs(receiver).app_data);
    }
    assert_eq!(received, [b"after ACK".to_vec()]);
}

#[test]
fn split_final_ack_preserves_buffered_server_data() {
    let builder = Config::builder().mtu(100).max_queue_tx(40).max_queue_rx(40);
    let mut expected: Vec<_> = (0..39).map(|n| vec![n; 78]).collect();
    let (mut client, mut server, now, mut packets) =
        handshake_with_server_data(false, builder, &expected);
    assert_eq!(packets.len(), 40);
    assert_eq!(drain_outputs(&mut server).timeout, Some(now));
    assert_eq!(
        server
            .send_application_data(b"later")
            .expect("accept later send"),
        5
    );
    expected.push(b"later".to_vec());
    packets.extend(drain_outputs(&mut server).packets);
    server.handle_timeout(now).expect("resume buffered sends");
    let rest = drain_outputs(&mut server);
    assert!(rest.timeout.expect("next deadline") > now);
    packets.extend(rest.packets);
    let mut received = Vec::new();
    for packet in packets {
        client
            .handle_packet(&packet)
            .expect("receive ACKs and data");
        let output = drain_outputs(&mut client);
        assert!(output.packets.is_empty());
        received.extend(output.app_data);
    }
    assert_eq!(received, expected);
    assert_connection_survives(&mut client, &mut server, now);
}

#[test]
fn client_drains_small_buffered_writes_across_datagram_and_queue_limits() {
    let (mut client, mut server, now) = new_pair(false, Config::builder().max_queue_tx(2));
    let expected: Vec<_> = (0..80).map(|n| vec![n]).collect();
    for data in &expected {
        client.send_application_data(data).expect("buffer data");
        assert!(drain_outputs(&mut client).packets.is_empty());
    }
    let output = connect_client(&mut client, &mut server, now);
    assert_eq!(output.timeout, Some(now));
    let mut packets = output.packets;
    client.close().expect("close while draining");
    for _ in 0..5 {
        let output = drain_outputs(&mut client);
        packets.extend(output.packets);
        if output.timeout != Some(now) {
            break;
        }
        client.handle_timeout(now).expect("resume queued writes");
    }
    assert_data_then_close(&mut server, packets, &expected);
}

#[test]
fn close_splits_alert_after_sixteen_buffered_records() {
    let builder = Config::builder().mtu(1200).max_queue_tx(2);
    let mut expected = vec![vec![0; 1178]];
    expected.extend((1..=16).map(|n| vec![n]));
    let (mut client, mut server, _, mut packets) =
        handshake_with_server_data(false, builder, &expected);
    assert_eq!(packets.len(), 2);
    server.close().expect("close behind small records");
    packets.extend(drain_outputs(&mut server).packets);
    assert_data_then_close(&mut client, packets, &expected);
}

fn assert_data_then_close(receiver: &mut Dtls, packets: Vec<Vec<u8>>, expected: &[Vec<u8>]) {
    let mut received = Vec::new();
    let mut closed = false;
    for packet in packets {
        assert!(!closed);
        receiver.handle_packet(&packet).expect("receive packet");
        let output = drain_outputs(receiver);
        received.extend(output.app_data);
        closed = output.close_notify;
    }
    assert_eq!(received, expected);
    assert!(closed);
}

#[test]
fn close_drains_buffered_server_data_before_the_alert() {
    for peer_first in [false, true] {
        assert_buffered_close(peer_first);
    }
}

fn assert_buffered_close(peer_first: bool) {
    let builder = Config::builder().mtu(100).max_queue_tx(40).max_queue_rx(40);
    let expected: Vec<_> = (0..120).map(|n| vec![n; 78]).collect();
    let (mut client, mut server, now, mut packets) =
        handshake_with_server_data(false, builder, &expected);
    if peer_first {
        client.close().expect("client closes first");
        for packet in drain_outputs(&mut client).packets {
            server.handle_packet(&packet).expect("peer close");
            let output = drain_outputs(&mut server);
            assert!(output.close_notify);
            packets.extend(output.packets);
        }
    }
    server.close().expect("defer close behind accepted sends");
    assert!(server.is_closing());
    for _ in 0..5 {
        let output = drain_outputs(&mut server);
        packets.extend(output.packets);
        if output.timeout.expect("deadline") > now {
            break;
        }
        server.close().expect("repeated close");
        packets.extend(drain_outputs(&mut server).packets);
        server.handle_timeout(now).expect("drain next batch");
    }
    assert_data_then_close(&mut client, packets, &expected);
    if !peer_first {
        client.close().expect("reply to close_notify");
        assert!(accept_packets(&mut server, drain_outputs(&mut client).packets).is_empty());
    }
    assert!(server.is_closed());
}

#[test]
fn peer_close_retires_unacknowledged_finished() {
    let (mut client, mut server, now, _lost_ack) =
        handshake_with_held_final_ack(false, Config::builder());
    server.close().expect("close after handshake");
    let close = drain_outputs(&mut server);
    assert_eq!(close.packets.len(), 1);
    client.handle_packet(&close.packets[0]).expect("peer close");
    let output = drain_outputs(&mut client);
    assert!(output.close_notify);
    assert!(output.timeout.expect("idle deadline") > now + Duration::from_secs(300));
    assert_application_data(&mut client, &mut server);
}

#[test]
fn key_update_does_not_replace_unacknowledged_finished() {
    let (mut client, mut server, now, _lost_ack) =
        handshake_with_held_final_ack(false, Config::builder().aead_encryption_limit(1));
    client.send_application_data(b"trigger").expect("send data");
    let output = drain_outputs(&mut client);
    assert!(output.timeout.expect("flight timer") > now);
    client.handle_timeout(now).expect("no premature update");
    assert!(drain_outputs(&mut client).packets.is_empty());
    let retry = retransmit_final_flight(&mut client, now);
    let ack = accept_packets(&mut server, retry);
    assert!(!ack.is_empty());
    let update = accept_packets(&mut client, ack);
    assert!(!update.is_empty(), "update starts after the final ACK");
}

#[test]
fn server_does_not_ack_retried_final_flight_after_close() {
    for auto in [false, true] {
        let (mut client, mut server, now, _lost_ack) =
            handshake_with_held_final_ack(auto, Config::builder());
        server.close().expect("close server write side");
        assert_eq!(drain_outputs(&mut server).packets.len(), 1);
        let retry = retransmit_final_flight(&mut client, now);
        assert!(accept_packets(&mut server, retry).is_empty());
    }
}

#[test]
fn final_flight_accepts_late_ack_for_original_transmission() {
    for auto in [false, true] {
        let (mut client, mut server, now, ack) =
            handshake_with_held_final_ack(auto, Config::builder());
        let _lost_retransmissions = retransmit_final_flight(&mut client, now);

        assert!(accept_packets(&mut client, ack).is_empty());
        // The original ACK is sufficient even if the retransmission is lost.
        assert_connection_survives(&mut client, &mut server, now);
    }
}

#[test]
fn final_flight_recovers_after_lost_ack() {
    for auto in [false, true] {
        let (mut client, mut server, now, _lost_ack) =
            handshake_with_held_final_ack(auto, Config::builder());
        let retransmission = retransmit_final_flight(&mut client, now);

        let ack = accept_packets(&mut server, retransmission);
        assert!(!ack.is_empty(), "server must retransmit its final ACK");
        assert!(accept_packets(&mut client, ack).is_empty());
        assert_connection_survives(&mut client, &mut server, now);
    }
}

#[test]
fn lost_certificate_ack_recovers_without_retransmitting_finished() {
    let builder = Config::builder().mtu(100).max_queue_tx(40).max_queue_rx(40);
    let (mut client, mut server, now, mut ack) = handshake_with_held_final_ack(false, builder);
    assert!(ack.len() > 1, "final ACK must span multiple datagrams");
    ack.remove(0);
    // Deliver the ACK for Finished, but lose the response to the fast retry.
    let retry = accept_packets(&mut client, ack);
    assert!(!retry.is_empty());
    let _lost_reply = accept_packets(&mut server, retry);
    client
        .handle_timeout(now + Duration::from_secs(7))
        .expect("retry certificate");
    let fragments = drain_outputs(&mut client).packets;
    assert!(!fragments.is_empty());
    let replies = accept_packets(&mut server, fragments);
    assert!(
        !replies.is_empty(),
        "re-ACK retransmitted certificate fragments"
    );
    assert!(accept_packets(&mut client, replies).is_empty());
    assert_connection_survives(&mut client, &mut server, now);
}
