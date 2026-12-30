//! Randomized DTLS 1.3 connections over an impaired network.
//!
//! Each seed picks a configuration, network and traffic pattern, then runs a whole
//! connection in virtual time: handshake, application data, KeyUpdates and shutdown.
//! Endpoints are only woken by packets and by the deadlines they return.
//!
//! Set `IMPAIRMENT_SEEDS=100..5000` to run other seeds. A seed fixes the scenario, but
//! ECDSA signature lengths vary between runs and can shift individual datagrams.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

use dimpl::certificate::generate_self_signed_certificate;
use dimpl::{Config, Dtls, DtlsCertificate, Error, Output};

const DEFAULT_SEEDS: Range<u64> = 0..300;
const LATENCY: Duration = Duration::from_millis(20);
/// Unified header, inner content type and AEAD tag.
const RECORD_OVERHEAD: usize = 5 + 1 + 16;
/// Later than any armed timer, but well before the engine's idle deadline.
const IDLE: Duration = Duration::from_secs(365 * 24 * 60 * 60);
const MAX_STEPS: usize = 20_000;

#[test]
fn connections_survive_random_impairment() {
    let certificate = generate_self_signed_certificate().expect("certificate");
    let (seeds, custom) = match std::env::var("IMPAIRMENT_SEEDS") {
        Ok(value) => (parse_seeds(&value), true),
        Err(_) => (DEFAULT_SEEDS, false),
    };
    let mut coverage = Coverage::default();
    for seed in seeds {
        let scenario = Scenario::random(seed);
        // Captured by the test harness. On failure, the last line is the culprit.
        println!("{scenario:?}");
        Simulation::new(scenario, &certificate, &mut coverage).run();
    }
    println!("{coverage:?}");
    if !custom {
        coverage.assert_complete();
    }
}

fn parse_seeds(value: &str) -> Range<u64> {
    let (start, end) = value.split_once("..").expect("IMPAIRMENT_SEEDS=start..end");
    start.parse().expect("first seed")..end.parse().expect("end seed")
}

/// Proof that the sweep reached the interactions it exists to test.
#[derive(Debug, Default)]
struct Coverage {
    dropped: usize,
    duplicated: usize,
    reordered: usize,
    rotated: usize,
    deferred_closes: usize,
    half_open_writes: usize,
}

impl Coverage {
    fn assert_complete(&self) {
        assert!(self.dropped > 0, "no datagram was dropped");
        assert!(self.duplicated > 0, "no datagram was duplicated");
        assert!(self.reordered > 0, "no datagram was reordered");
        assert!(self.rotated > 0, "no endpoint rotated its keys");
        assert!(self.deferred_closes > 0, "no close waited for a backlog");
        assert!(self.half_open_writes > 0, "no write followed a peer close");
    }
}

#[derive(Debug, Clone)]
struct Scenario {
    seed: u64,
    mtu: usize,
    queue_tx: [usize; 2],
    encryption_limit: [u64; 2],
    rto: Duration,
    cookie: bool,
    client_certificate: bool,
    loss_percent: u64,
    duplicate_percent: u64,
    jitter: Duration,
    /// Whether endpoints learn the time on packet arrival or only on timeouts.
    clock_on_packet: bool,
    /// Messages accepted before the handshake, per side.
    backlog: [usize; 2],
    /// Messages sent by either side once connected.
    messages: usize,
    /// Only send single bytes, which packs as many records as possible per datagram.
    tiny_messages: bool,
    first_closer: usize,
    /// Close amid traffic after this many messages, or once everything settles.
    close_after: Option<usize>,
    /// The second close may cross the first one instead of answering it.
    crossing_close: bool,
}

impl Scenario {
    fn random(seed: u64) -> Self {
        let mut rng = Rng(seed);
        // Queues must hold a whole handshake flight, which depends on the MTU.
        let (mtu, min_queue) = rng.pick(&[(64, 52), (100, 26), (300, 9), (576, 5), (1150, 2)]);
        let limits = [1, 2, 3, 8, 1 << 23];
        let messages = rng.below(30) as usize;
        Self {
            seed,
            mtu,
            queue_tx: [0; 2].map(|_| min_queue + rng.pick(&[0, 1, 64])),
            encryption_limit: [0; 2].map(|_| rng.pick(&limits)),
            rto: Duration::from_millis(rng.pick(&[30, 300, 1000])),
            cookie: rng.chance(50),
            client_certificate: rng.chance(75),
            loss_percent: rng.pick(&[0, 0, 5, 15, 25]),
            duplicate_percent: rng.pick(&[0, 0, 10, 30]),
            jitter: Duration::from_millis(rng.pick(&[0, 0, 5, 30])),
            clock_on_packet: rng.chance(50),
            backlog: [0; 2].map(|_| rng.pick(&[0, 1, 17, 100])),
            messages,
            tiny_messages: rng.chance(30),
            first_closer: rng.below(2) as usize,
            close_after: rng.chance(60).then(|| {
                // Closing right after the handshake is the likeliest to find a backlog.
                if rng.chance(50) {
                    0
                } else {
                    rng.below(messages as u64 + 1) as usize
                }
            }),
            crossing_close: rng.chance(30),
        }
    }

    fn config(&self, side: usize) -> Arc<Config> {
        Arc::new(
            Config::builder()
                .mtu(self.mtu)
                .max_queue_tx(self.queue_tx[side])
                .max_queue_rx(400)
                .aead_encryption_limit(self.encryption_limit[side])
                .flight_start_rto(self.rto)
                // Losing every retry must be implausible, so any timeout is a bug.
                .flight_retries(14)
                .handshake_timeout(Duration::from_secs(30 * 24 * 60 * 60))
                .use_server_cookie(self.cookie)
                .require_client_certificate(self.client_certificate)
                .dangerously_set_rng_seed(self.seed)
                .build()
                .expect("scenario config"),
        )
    }

    fn in_order(&self) -> bool {
        self.loss_percent == 0 && self.jitter.is_zero()
    }
}

struct Simulation<'a> {
    scenario: Scenario,
    coverage: &'a mut Coverage,
    rng: Rng,
    now: Instant,
    /// Client, then server.
    peers: [Peer; 2],
    in_flight: Vec<Datagram>,
    datagrams_sent: u64,
    healed: bool,
}

struct Peer {
    dtls: Dtls,
    deadline: Instant,
    connected: bool,
    closed: bool,
    close_notify: bool,
    sent: Vec<Vec<u8>>,
    received: Vec<Vec<u8>>,
    last_arrival: u64,
}

struct Datagram {
    at: Instant,
    /// Send order, which also breaks ties between arrival times.
    order: u64,
    target: usize,
    data: Vec<u8>,
}

impl<'a> Simulation<'a> {
    fn new(scenario: Scenario, certificate: &DtlsCertificate, coverage: &'a mut Coverage) -> Self {
        let now = Instant::now();
        let peer = |side| {
            let mut dtls = Dtls::new_13(scenario.config(side), certificate.clone(), now);
            dtls.set_active(side == 0);
            Peer {
                dtls,
                deadline: now,
                connected: false,
                closed: false,
                close_notify: false,
                sent: Vec::new(),
                received: Vec::new(),
                last_arrival: 0,
            }
        };
        Self {
            peers: [peer(0), peer(1)],
            rng: Rng(!scenario.seed),
            scenario,
            coverage,
            now,
            in_flight: Vec::new(),
            datagrams_sent: 0,
            healed: false,
        }
    }

    fn run(mut self) {
        for side in 0..2 {
            for _ in 0..self.scenario.backlog[side] {
                self.send(side);
            }
        }
        self.connect();

        let closer = self.scenario.first_closer;
        for sent in 0..=self.scenario.messages {
            if self.scenario.close_after == Some(sent) {
                self.close(closer);
                // Closing an endpoint that has not connected would abort it instead.
                if self.scenario.crossing_close && self.peers[1 - closer].connected {
                    self.advance(LATENCY / 2);
                    self.close(1 - closer);
                }
            }
            let side = self.rng.below(2) as usize;
            if sent < self.scenario.messages && !self.peers[side].closed {
                self.send(side);
            }
            let pause = self.rng.below(40);
            self.advance(Duration::from_millis(pause));
        }

        self.healed = true;
        self.settle();
        if self.scenario.close_after.is_none() {
            self.probe();
            self.close(closer);
            self.settle();
        }
        // A half-open peer must stay usable until it closes as well.
        if !self.peers[1 - closer].closed {
            assert!(self.peers[1 - closer].close_notify, "close_notify lost");
            for _ in 0..3 {
                self.send(1 - closer);
                self.settle();
            }
            self.coverage.half_open_writes += 3;
            self.close(1 - closer);
        }
        self.settle();

        for side in 0..2 {
            assert!(self.peers[side].close_notify, "side {side}: no CloseNotify");
            assert!(self.peers[side].dtls.is_closed(), "side {side}: not closed");
            self.check_delivery(side);
        }
    }

    fn connect(&mut self) {
        // Closing cancels the client's Finished, so with loss the server might never
        // connect. Only an orderly network lets the client close before that.
        let closer = self.scenario.first_closer;
        let close_early = self.scenario.in_order() && self.scenario.close_after == Some(0);
        for _ in 0..MAX_STEPS {
            if self.peers.iter().all(|peer| peer.connected)
                || (close_early && self.peers[closer].connected)
            {
                return;
            }
            self.step();
        }
        panic!("handshake did not finish");
    }

    /// Both directions must still work once the network has recovered.
    fn probe(&mut self) {
        for _ in 0..3 {
            for side in 0..2 {
                self.send(side);
                self.settle();
                assert_eq!(
                    self.peers[1 - side].received.last(),
                    self.peers[side].sent.last(),
                    "side {side}: settled connection lost a message"
                );
            }
        }
    }

    fn check_delivery(&self, side: usize) {
        let sent = &self.peers[1 - side].sent;
        let received = &self.peers[side].received;
        if self.scenario.in_order() {
            assert_eq!(received, sent, "side {side}: lossless delivery");
            return;
        }
        let mut unique = HashSet::new();
        for message in received {
            assert!(sent.contains(message), "side {side}: corrupted message");
            assert!(unique.insert(message), "side {side}: replayed message");
        }
    }

    fn send(&mut self, side: usize) {
        let peer = &mut self.peers[side];
        // The repeated id makes every message unique and corruption visible.
        let id = u8::try_from(peer.sent.len()).expect("at most 256 messages");
        let max_len = self.scenario.mtu - RECORD_OVERHEAD;
        let len = if self.scenario.tiny_messages {
            1
        } else {
            self.rng.pick(&[1, 7, max_len / 2, max_len])
        };
        let message = vec![id; len];
        peer.dtls
            .send_application_data(&message)
            .expect("accept application data");
        peer.sent.push(message);
        self.poll(side);
    }

    fn close(&mut self, side: usize) {
        let peer = &mut self.peers[side];
        peer.dtls.close().expect("close");
        peer.closed = true;
        assert!(matches!(
            peer.dtls.send_application_data(b"late"),
            Err(Error::ConnectionClosed)
        ));
        self.poll(side);
        if self.peers[side].deadline <= self.now {
            self.coverage.deferred_closes += 1;
        }
    }

    /// Run every event due within `duration`.
    fn advance(&mut self, duration: Duration) {
        let end = self.now + duration;
        for _ in 0..MAX_STEPS {
            if self.next_event() > end {
                self.now = end;
                return;
            }
            self.step();
        }
        panic!("too many events within {duration:?}");
    }

    /// Run until no datagram is in flight and neither endpoint has a timer armed.
    fn settle(&mut self) {
        for _ in 0..MAX_STEPS {
            if self.next_event() > self.now + IDLE {
                return;
            }
            self.step();
        }
        panic!("connection did not settle");
    }

    fn next_event(&self) -> Instant {
        self.in_flight
            .iter()
            .map(|datagram| datagram.at)
            .chain(self.peers.iter().map(|peer| peer.deadline))
            .min()
            .expect("peers always have a deadline")
    }

    fn step(&mut self) {
        self.now = self.now.max(self.next_event());
        // Timers first: a due deadline is always handled before new input.
        if let Some(side) = (0..2).find(|&side| self.peers[side].deadline <= self.now) {
            self.wake(side);
            return;
        }
        let index = (0..self.in_flight.len())
            .min_by_key(|&index| (self.in_flight[index].at, self.in_flight[index].order))
            .expect("no timer is due, so a datagram must be");
        let datagram = self.in_flight.swap_remove(index);
        let side = datagram.target;
        if self.scenario.clock_on_packet {
            self.peers[side]
                .dtls
                .handle_timeout(self.now)
                .expect("update clock");
            self.poll(side);
        }
        let peer = &mut self.peers[side];
        if datagram.order < peer.last_arrival {
            self.coverage.reordered += 1;
        }
        peer.last_arrival = peer.last_arrival.max(datagram.order);
        peer.dtls
            .handle_packet(&datagram.data)
            .expect("genuine datagrams are never fatal");
        self.poll(side);
    }

    fn wake(&mut self, side: usize) {
        self.peers[side]
            .dtls
            .handle_timeout(self.now)
            .expect("timeout must not be fatal");
        let outputs = self.poll(side);
        assert!(
            outputs > 0 || self.peers[side].deadline > self.now,
            "side {side}: immediate deadline without progress"
        );
    }

    /// Poll to `Timeout` and return the number of outputs before it.
    fn poll(&mut self, side: usize) -> usize {
        let mut buffer = [0; 2048];
        for outputs in 0..1000 {
            let peer = &mut self.peers[side];
            let data = match peer.dtls.poll_output(&mut buffer) {
                Output::Timeout(at) => {
                    peer.deadline = at;
                    return outputs;
                }
                Output::Packet(data) => data.to_vec(),
                Output::Connected => {
                    assert!(!peer.connected, "side {side}: connected twice");
                    peer.connected = true;
                    continue;
                }
                Output::ApplicationData(data) => {
                    assert!(peer.connected, "side {side}: early application data");
                    peer.received.push(data.to_vec());
                    continue;
                }
                Output::CloseNotify => {
                    assert!(!peer.close_notify, "side {side}: repeated CloseNotify");
                    peer.close_notify = true;
                    continue;
                }
                Output::BufferTooSmall { .. } => panic!("buffer exceeds every MTU"),
                _ => continue,
            };
            self.transmit(side, data);
        }
        panic!("side {side}: polling never reached Timeout");
    }

    fn transmit(&mut self, side: usize, data: Vec<u8>) {
        assert!(data.len() <= self.scenario.mtu, "datagram exceeds MTU");
        // A unified header with epoch bits 0 means epoch 4, so the keys have rotated.
        if data[0] >> 5 == 1 && data[0] & 3 == 0 {
            self.coverage.rotated += 1;
        }
        // close_notify is never retransmitted, and a peer that misses it cannot tell
        // why its KeyUpdate goes unanswered. Do not lose datagrams after close().
        let lossy = !self.healed && !self.peers[side].closed;
        if lossy && self.rng.chance(self.scenario.loss_percent) {
            self.coverage.dropped += 1;
            return;
        }
        let copies = if self.rng.chance(self.scenario.duplicate_percent) {
            self.coverage.duplicated += 1;
            2
        } else {
            1
        };
        for _ in 0..copies {
            let jitter = self.rng.below(self.scenario.jitter.as_millis() as u64 + 1);
            self.datagrams_sent += 1;
            self.in_flight.push(Datagram {
                at: self.now + LATENCY + Duration::from_millis(jitter),
                order: self.datagrams_sent,
                target: 1 - side,
                data: data.clone(),
            });
        }
    }
}

/// SplitMix64, which unlike xorshift accepts any seed including zero.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    fn pick<T: Copy>(&mut self, options: &[T]) -> T {
        options[self.below(options.len() as u64) as usize]
    }
}
