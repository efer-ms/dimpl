use std::collections::VecDeque;
use std::mem;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use arrayvec::ArrayVec;

use super::queue::{QueueRx, QueueTx};
use crate::buffer::{Buf, BufferPool, TmpBuf, ToBuf};
use crate::crypto::Aad;
use crate::crypto::Cipher;
use crate::crypto::HmacProvider;
use crate::crypto::Nonce;
use crate::crypto::SigningKey;
use crate::crypto::SupportedDtls13CipherSuite;
use crate::crypto::SupportedKxGroup;
use crate::crypto::prf_hkdf;
use crate::dtls13::incoming::{Incoming, MAX_RECORDS_PER_DATAGRAM, Record, RecordHandler};
use crate::dtls13::message::Body;
use crate::dtls13::message::ContentType;
use crate::dtls13::message::Dtls13CipherSuite;
use crate::dtls13::message::Dtls13Record;
use crate::dtls13::message::Handshake;
use crate::dtls13::message::Header;
use crate::dtls13::message::KeyUpdateRequest;
use crate::dtls13::message::MAX_DEFRAGMENT_HANDSHAKES;
use crate::dtls13::message::MessageType;
use crate::dtls13::message::Sequence;
use crate::timer::{HandshakeTimers, Timeout, deadline};
use crate::types::{HashAlgorithm, Random};
use crate::window::ReplayWindow;
use crate::{Config, CryptoError, DtlsCertificate, Error, InternalError, Output, SeededRng};

/// How far past the awaited handshake message a queued fragment may be. The
/// longest flight has six messages, which puts a peer at most five ahead. The
/// rest is margin.
const MAX_HANDSHAKE_SEQ_AHEAD: u16 = 8;

/// Bound record-number history retained in each saved record's pooled buffer.
const MAX_PREVIOUS_TRANSMISSIONS: usize = 32;

/// Maximum DTLS sequence number (2^48 - 1). Per RFC 9147 §4.2,
/// implementations MUST NOT allow the sequence number to wrap.
const MAX_SEQUENCE_NUMBER: u64 = (1u64 << 48) - 1;

pub struct Engine {
    /// Configuration options.
    config: Arc<Config>,

    /// Saved certificate
    certificate: DtlsCertificate,

    /// Seedable random number generator for deterministic testing
    rng: SeededRng,

    /// Pool of buffers
    buffers_free: BufferPool,

    /// Counters for sending DTLSPlaintext during epoch 0.
    sequence_epoch_0: Sequence,

    /// Queue of incoming packets.
    queue_rx: QueueRx,

    /// Queue of outgoing packets.
    queue_tx: QueueTx,

    /// Accepted application writes waiting for handshake completion or transmit capacity.
    queued_data: VecDeque<Buf>,

    /// The cipher suite in use. Set by ServerHello.
    cipher_suite: Option<Dtls13CipherSuite>,

    /// Handshake send keys (epoch 2)
    hs_send_keys: Option<EpochKeys>,

    /// Handshake receive keys (epoch 2)
    hs_recv_keys: Option<EpochKeys>,

    /// Expected next receive sequence number for epoch 2 (handshake)
    hs_expected_recv_seq: u64,

    /// Application send epoch (3 initially, increments on KeyUpdate)
    app_send_epoch: u16,

    /// Sequence number for handshake epoch (epoch 2) sending
    hs_send_seq: u64,

    /// Sequence number within current send epoch
    app_send_seq: u64,

    /// Application send keys (only latest epoch; replaced on KeyUpdate)
    app_send_keys: Option<EpochKeys>,

    /// Previous application send keys, retained for KeyUpdate retransmission.
    prev_app_send_keys: Option<EpochKeys>,

    /// Epoch of the previous send keys.
    prev_app_send_epoch: u16,

    /// Next sequence number on the previous send epoch (for retransmissions).
    prev_app_send_seq: u64,

    /// Application receive keys. Multiple epochs may coexist due to KeyUpdate.
    app_recv_keys: ArrayVec<RecvEpochEntry, 4>,

    /// Whether the remote peer has enabled encryption
    peer_encryption_enabled: bool,

    /// Signing key for CertificateVerify
    signing_key: Box<dyn SigningKey>,

    /// Whether this engine is for a client (true) or server (false)
    is_client: bool,

    /// Expected peer handshake sequence number
    peer_handshake_seq_no: u16,

    /// Next handshake message sequence number for sending
    next_handshake_seq_no: u16,

    /// Handshakes collected for hash computation.
    /// TLS 1.3 transcript: msg_type(1) + length(3), no DTLS framing.
    pub(crate) transcript: Buf,

    /// Anti-replay window for handshake epoch (epoch 2)
    hs_replay: ReplayWindow,

    /// Record numbers of received handshake records, for ACK generation.
    /// Each entry is (epoch, sequence_number).
    received_record_numbers: ArrayVec<(u64, u64), 32>,

    /// ACK batch to resume on the next timeout after polling drains the transmit queue.
    pending_ack: Option<PendingAck>,

    /// Deadline for sending a handshake ACK on the highest available epoch.
    /// Set when we detect gaps or partial flights during handshake.
    handshake_ack_deadline: Option<AckDeadline>,

    /// Remaining record slots in the last datagram. Zero seals it for retransmission.
    datagram_slots: usize,

    /// The records that have been sent in the current flight.
    flight_saved_records: Vec<Entry>,

    /// Permit one ACK-driven retry per flight; further loss uses the flight timer.
    fast_retry: FastRetry,

    timers: HandshakeTimers,

    /// Whether we are ready to release application data from poll_output.
    release_app_data: bool,

    /// Exporter master secret for TLS 1.3 exporters (RFC 8446 Section 7.5).
    exporter_master_secret: Option<Buf>,

    /// Number of AEAD encryptions on the current application send keys.
    app_send_record_count: u64,

    /// Jittered threshold for the current key epoch. When `app_send_record_count`
    /// reaches this value, a KeyUpdate is triggered. Randomized to
    /// `[3/4 * configured_limit, configured_limit]` to prevent both sides from
    /// initiating KeyUpdate simultaneously when using the same config.
    aead_encryption_threshold: u64,

    /// A requested response takes precedence over a locally triggered update.
    pending_key_update: Option<KeyUpdateRequest>,

    /// A locally sent KeyUpdate is awaiting its ACK. Send keys are rotated only
    /// after that ACK arrives, so application data continues on the old epoch.
    key_update_in_flight: bool,

    /// Sequence number of the received close_notify alert, if any.
    /// Per RFC 9147 §5.10, any data with an epoch/sequence number pair
    /// after this must be discarded; earlier records are still valid.
    close_notify_sequence: Option<Sequence>,

    /// Whether [`Output::CloseNotify`] has already been emitted.
    close_notify_reported: bool,

    /// No new ACKs may follow our close_notify, even for a retried final flight.
    write_closed: bool,
}

struct EpochKeys {
    cipher: Box<dyn Cipher>,
    iv: [u8; 12],
    traffic_secret: Buf,
    sn_key: Buf,
}

struct RecvEpochEntry {
    epoch: u16,
    keys: EpochKeys,
    expected_recv_seq: u64,
    replay: ReplayWindow,
}

enum PendingAck {
    /// Keep the full prefix for repeated partial ACKs.
    Partial { offset: usize },
    /// Consume acknowledged entries as they are queued.
    Immediate,
}

#[derive(Clone, Copy)]
enum AckDeadline {
    /// A new gap can bring the first ACK forward.
    Initial(Instant),
    /// A persistent gap must not bypass the delay between ACKs.
    Paced(Instant),
}

impl AckDeadline {
    fn at(self) -> Instant {
        match self {
            Self::Initial(at) | Self::Paced(at) => at,
        }
    }
}

#[derive(PartialEq)]
enum FastRetry {
    Ready,
    Pending,
    Waiting(Instant),
    Used,
}

#[derive(Debug)]
struct Entry {
    content_type: ContentType,
    epoch: u16,
    send_seq: u64,
    fragment_len: usize,
    /// Payload followed by prior transmission sequence numbers (8 bytes each).
    fragment: Buf,
    acked: bool,
}

enum PollOutput<'a> {
    Data(&'a [u8]),
    BufferTooSmall { needed: usize },
    None(&'a mut [u8]),
}

impl Engine {
    pub fn new(config: Arc<Config>, certificate: DtlsCertificate) -> Self {
        let mut rng = SeededRng::new(config.rng_seed(), config.crypto_provider().secure_random);

        let timers = HandshakeTimers::new(&config, &mut rng);

        let signing_key = config
            .crypto_provider()
            .key_provider
            .load_private_key(&certificate.private_key)
            .expect("Failed to load private key");

        let aead_encryption_threshold =
            jittered_aead_threshold(config.aead_encryption_limit(), &mut rng);
        let mut buffers_free = BufferPool::default();
        let transcript = buffers_free.pop();

        Self {
            config,
            certificate,
            rng,
            buffers_free,
            sequence_epoch_0: Sequence::new(0),
            queue_rx: QueueRx::new(),
            queue_tx: QueueTx::new(),
            queued_data: VecDeque::new(),
            cipher_suite: None,
            hs_send_keys: None,
            hs_recv_keys: None,
            hs_expected_recv_seq: 0,
            app_send_epoch: 3,
            hs_send_seq: 0,
            app_send_seq: 0,
            app_send_keys: None,
            prev_app_send_keys: None,
            prev_app_send_epoch: 0,
            prev_app_send_seq: 0,
            app_recv_keys: ArrayVec::new(),
            peer_encryption_enabled: false,
            signing_key,
            is_client: false,
            peer_handshake_seq_no: 0,
            next_handshake_seq_no: 0,
            transcript,
            hs_replay: ReplayWindow::new(),
            received_record_numbers: ArrayVec::new(),
            pending_ack: None,
            handshake_ack_deadline: None,
            datagram_slots: 0,
            flight_saved_records: Vec::new(),
            fast_retry: FastRetry::Ready,
            timers,
            release_app_data: false,
            exporter_master_secret: None,
            app_send_record_count: 0,
            aead_encryption_threshold,
            pending_key_update: None,
            key_update_in_flight: false,
            close_notify_sequence: None,
            close_notify_reported: false,
            write_closed: false,
        }
    }

    pub fn into_fallback(self) -> (Arc<Config>, DtlsCertificate, Timeout) {
        (
            self.config,
            self.certificate,
            self.timers.handshake_deadline(),
        )
    }

    pub fn set_client(&mut self, is_client: bool) {
        self.is_client = is_client;
    }

    pub fn start_handshake(&mut self, now: Instant) {
        self.timers.start_handshake(now);
    }

    /// Inject a pre-built hybrid ClientHello into this engine.
    ///
    /// Inject the transcript and state from a hybrid ClientHello that was
    /// already sent on the wire by [`ClientPending`].
    ///
    /// Sets the transcript, advances the handshake sequence number to 1,
    /// and bumps the epoch-0 record sequence so subsequent records don't
    /// collide.  Does **not** enqueue the record for output — the hybrid
    /// CH was already transmitted. Retains its outstanding retry state.
    pub fn inject_hybrid_client_hello(
        &mut self,
        transcript_bytes: &[u8],
        fragment: &[u8],
        timers: HandshakeTimers,
    ) {
        self.timers = timers;
        self.transcript.extend_from_slice(transcript_bytes);
        let mut saved_fragment = self.pop_buffer();
        saved_fragment.extend_from_slice(fragment);
        self.flight_saved_records.push(Entry {
            content_type: ContentType::Handshake,
            epoch: 0,
            send_seq: 0,
            fragment_len: fragment.len(),
            fragment: saved_fragment,
            acked: false,
        });
        self.next_handshake_seq_no = 1;
        // Advance past the record sequence used by the hybrid CH.
        // Defense-in-depth: guard against epoch-0 sequence overflow.
        if self.sequence_epoch_0.sequence_number < MAX_SEQUENCE_NUMBER {
            self.sequence_epoch_0.sequence_number += 1;
        }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn cipher_suite(&self) -> Option<Dtls13CipherSuite> {
        self.cipher_suite
    }

    pub fn set_cipher_suite(&mut self, cipher_suite: Dtls13CipherSuite) {
        self.cipher_suite = Some(cipher_suite);
    }

    pub fn app_send_epoch(&self) -> u16 {
        self.app_send_epoch
    }

    pub fn is_key_update_in_flight(&self) -> bool {
        self.key_update_in_flight
    }

    /// Never replace an outstanding flight, including the client's unacknowledged Finished.
    fn pending_key_update(&self) -> Option<KeyUpdateRequest> {
        if self.write_closed || !self.release_app_data || !self.flight_saved_records.is_empty() {
            None
        } else {
            self.pending_key_update
        }
    }

    fn maybe_send_key_update(&mut self) -> Result<(), Error> {
        if self.has_tx_capacity()
            && let Some(request) = self.pending_key_update()
        {
            self.create_key_update(request)?;
            self.pending_key_update = None;
        }
        Ok(())
    }

    pub fn progress_key_update(
        &mut self,
        buffer: &mut Buf,
        draining: bool,
    ) -> Result<(), InternalError> {
        // A requested response also satisfies an unsent automatic update.
        if let Some(handshake) =
            self.next_handshake_no_transcript(MessageType::KeyUpdate, buffer)?
        {
            let Body::KeyUpdate(request) = handshake.body else {
                unreachable!()
            };
            self.update_recv_keys()?;
            self.send_ack()?;
            if request == KeyUpdateRequest::UpdateRequested && !self.is_key_update_in_flight() {
                self.pending_key_update = Some(KeyUpdateRequest::UpdateNotRequested);
            }
            self.advance_peer_handshake_seq();
            debug!("Received KeyUpdate (request={request:?})");
        } else if !draining {
            self.maybe_send_key_update()?;
        }
        Ok(())
    }

    pub fn is_cipher_suite_allowed(&self, suite: Dtls13CipherSuite) -> bool {
        self.config
            .dtls13_cipher_suites()
            .any(|cs| cs.suite() == suite)
    }

    pub fn certificate_der(&self) -> &[u8] {
        &self.certificate.certificate
    }

    pub fn signing_key(&mut self) -> &mut dyn SigningKey {
        &mut *self.signing_key
    }

    /// Unconsumed records for protocol-state validation.
    pub fn pending_records(&self) -> impl Iterator<Item = &Record> {
        self.queue_rx
            .iter()
            .flat_map(|incoming| incoming.records().iter())
            .filter(|record| !record.is_handled())
    }

    /// Queue a datagram and report whether it contains the first ClientHello fragment.
    pub fn parse_packet(&mut self, packet: &[u8]) -> Result<bool, InternalError> {
        let cs = self.cipher_suite;
        let incoming = Incoming::parse_packet(packet, self, cs)?;
        if let Some(incoming) = incoming {
            // A reordered protected flight can be retransmitted once keys are ready.
            // A coalesced flight starts with its plaintext key-establishing records.
            if !self.peer_encryption_enabled
                && Dtls13Record::is_ciphertext_header(incoming.first().buffer()[0])
            {
                self.recycle_incoming(incoming);
                return Ok(false);
            }
            let is_client_hello = self.insert_incoming(incoming)?;
            return Ok(is_client_hello);
        }

        Ok(false)
    }

    /// Discard ciphertext still awaiting keys after processing the datagram.
    pub fn discard_undecryptable(&mut self) {
        if self.peer_encryption_enabled {
            return;
        }
        for incoming in self.queue_rx.iter() {
            for record in incoming.records().iter() {
                if Dtls13Record::is_ciphertext_header(record.buffer()[0]) {
                    record.set_handled();
                }
            }
        }
        self.purge_handled_queue_rx();
    }

    fn insert_incoming(&mut self, incoming: Incoming) -> Result<bool, Error> {
        if incoming.first().first_handshake().is_some() {
            self.insert_incoming_handshake(incoming)
        } else {
            self.insert_incoming_non_handshake(incoming).map(|_| false)
        }
    }

    fn insert_incoming_handshake(&mut self, incoming: Incoming) -> Result<bool, Error> {
        let first_record = incoming.first();
        let handshake = first_record
            .first_handshake()
            .expect("caller ensures handshake");

        let key_current = (
            handshake.header.message_seq,
            handshake.header.fragment_offset,
        );

        let maybe_dupe_seq = incoming
            .records()
            .iter()
            .filter_map(|r| r.first_handshake())
            .filter_map(|h| h.dupe_triggers_resend())
            .next();

        if let Some(dupe_seq) = maybe_dupe_seq {
            // Only answer an already processed flight when we have a saved response.
            if dupe_seq < self.peer_handshake_seq_no
                && (self.is_client || !self.release_app_data)
                && !self.flight_saved_records.is_empty()
                && !self.flight_saved_records.iter().any(|entry| entry.acked)
            {
                // Reserve a resend and advance backoff using the same budget as
                // timed retries, so duplicates cannot bypass flight_retries.
                let resend_requested = self.timers.request_resend(&mut self.rng);
                if resend_requested && let Err(error) = self.flight_resend("dupe triggers resend") {
                    self.recycle_incoming(incoming);
                    return Err(error);
                }
            }
        }

        let is_session_ticket = self.is_client
            && handshake.header.msg_type == MessageType::NewSessionTicket
            && first_record.record().sequence.epoch >= 3;

        // Drop old duplicates we've already processed
        if handshake.header.message_seq < self.peer_handshake_seq_no {
            if let Err(error) = self.ack_processed_records(&incoming) {
                self.recycle_incoming(incoming);
                return Err(error);
            }
            // A selective retransmission can pack them ahead of records we still need.
            return match self.discard_processed_handshakes(incoming) {
                Some(fresh) => self.insert_incoming(fresh),
                None => Ok(false),
            };
        }

        // Reject new handshakes after initial handshake is complete,
        // but allow KeyUpdate and server-issued session tickets.
        if self.release_app_data
            && handshake.header.message_seq >= self.peer_handshake_seq_no
            && handshake.header.msg_type != MessageType::KeyUpdate
            && !is_session_ticket
        {
            self.recycle_incoming(incoming);
            return Err(Error::RenegotiationAttempt);
        }

        // Only initial handshake flights have this bound. Post-handshake
        // tickets and KeyUpdates may arrive further out of order.
        let seq = handshake.header.message_seq;
        let seq_ahead = seq.saturating_sub(self.peer_handshake_seq_no);
        if !self.release_app_data && seq_ahead > MAX_HANDSHAKE_SEQ_AHEAD {
            self.recycle_incoming(incoming);
            return Ok(false);
        }

        let is_client_hello = first_record.record().sequence.epoch == 0
            && handshake.header.msg_type == MessageType::ClientHello
            && handshake.header.message_seq == self.peer_handshake_seq_no;

        let search_result = self.queue_rx.binary_search_by(|item| {
            let key_other = item
                .first()
                .first_handshake()
                .as_ref()
                .map(|h| (h.header.message_seq, h.header.fragment_offset))
                .unwrap_or((u16::MAX, u32::MAX));
            key_other.cmp(&key_current)
        });

        match search_result {
            Err(index) => {
                let sorts_before_last = index < self.queue_rx.len();
                if !self.make_room(sorts_before_last) {
                    self.recycle_incoming(incoming);
                    return Ok(false);
                }
                // Track received record numbers for ACK generation
                for record in incoming.records().iter() {
                    let seq = record.record().sequence;
                    if seq.epoch == 2 && record.record().content_type == ContentType::Handshake {
                        let _ = self
                            .received_record_numbers
                            .try_push((seq.epoch as u64, seq.sequence_number));
                    }
                }
                self.queue_rx.insert(index, incoming);
            }
            Ok(index) => {
                // Duplicate message_seq + fragment_offset. Replace if either:
                // (a) the existing entry was already consumed (handled), so a
                //     fresh retransmission (e.g., CH2 after HRR) can be processed.
                // (b) the existing entry looks corrupted: its total `length`
                //     differs from `fragment_length` while the new entry's match,
                //     indicating the retransmission corrected a bit-flip.
                let existing = &self.queue_rx[index];
                let should_replace = existing.first().is_handled() || {
                    let existing_corrupt = existing
                        .first()
                        .first_handshake()
                        .map(|h| h.header.length != h.header.fragment_length)
                        .unwrap_or(false);
                    let incoming_ok = incoming
                        .first()
                        .first_handshake()
                        .map(|h| h.header.length == h.header.fragment_length)
                        .unwrap_or(false);
                    existing_corrupt && incoming_ok
                };
                if should_replace {
                    for record in incoming.records().iter() {
                        let seq = record.record().sequence;
                        if seq.epoch == 2 && record.record().content_type == ContentType::Handshake
                        {
                            let _ = self
                                .received_record_numbers
                                .try_push((seq.epoch as u64, seq.sequence_number));
                        }
                    }
                    let replaced = std::mem::replace(&mut self.queue_rx[index], incoming);
                    self.recycle_incoming(replaced);
                } else {
                    self.recycle_incoming(incoming);
                }
            }
        }

        Ok(is_client_hello)
    }

    /// Remove already processed handshakes, or return `None` if nothing else is left.
    fn discard_processed_handshakes(&mut self, mut incoming: Incoming) -> Option<Incoming> {
        for mut record in mem::take(incoming.records_mut()) {
            record.retain_handshakes(|h| h.header.message_seq >= self.peer_handshake_seq_no);
            let is_handshake = record.record().content_type == ContentType::Handshake;
            if is_handshake && record.handshakes().is_empty() {
                self.push_buffer(record.into_buffer());
            } else {
                incoming.records_mut().push(record);
            }
        }
        (!incoming.records().is_empty()).then_some(incoming)
    }

    /// Whether the queue has room for another entry.
    ///
    /// Until the peer's keys are installed nothing queued is authenticated, so
    /// a full queue may give up its last entry for a fragment the handshake
    /// reaches sooner. Otherwise the caller drops the datagram, like one lost
    /// in transit.
    fn make_room(&mut self, may_evict_last: bool) -> bool {
        if self.queue_rx.len() < self.config.max_queue_rx() {
            return true;
        }

        if self.peer_encryption_enabled || !may_evict_last {
            debug!(
                "Receive queue full (max {}): {:?}",
                self.config.max_queue_rx(),
                self.queue_rx
            );
            return false;
        }

        if let Some(last) = self.queue_rx.pop_back() {
            self.recycle_incoming(last);
        }

        true
    }

    fn insert_incoming_non_handshake(&mut self, incoming: Incoming) -> Result<(), Error> {
        let first = incoming.first();
        let seq_current = first.record().sequence;

        let search_result = self
            .queue_rx
            .binary_search_by_key(&seq_current, |item| item.first().record().sequence);

        match search_result {
            // Record order alone cannot justify evicting a queued entry.
            Err(index) if self.make_room(false) => self.queue_rx.insert(index, incoming),
            Err(_) => self.recycle_incoming(incoming),
            Ok(_) => {
                // Duplicate - silently drop. For encrypted records (epoch >= 2) the replay
                // window filters most duplicates, but undecrypted ciphertext records can
                // reach here before enable_peer_encryption is called.
                self.recycle_incoming(incoming);
            }
        }

        Ok(())
    }

    fn recycle_incoming(&mut self, incoming: Incoming) {
        for record in incoming.into_records() {
            self.push_buffer(record.into_buffer());
        }
    }

    pub fn handle_timeout(&mut self, now: Instant) -> Result<(), Error> {
        if self
            .timers
            .handle_timeout(now, &mut self.rng)
            .map_err(Error::Timeout)?
        {
            if matches!(self.fast_retry, FastRetry::Waiting(_)) {
                self.fast_retry = FastRetry::Used;
            }
            self.flight_resend("flight timeout")?;
        } else if matches!(self.fast_retry, FastRetry::Waiting(at) if now >= at) {
            self.fast_resend(self.flight_saved_records.len())?;
        }

        self.maybe_schedule_handshake_ack(now);
        self.maybe_flush_handshake_ack(now)
    }

    pub fn poll_output<'a>(&mut self, buf: &'a mut [u8], now: Instant) -> Output<'a> {
        self.purge_handled_queue_rx();

        let buf = match self.poll_app_data(buf) {
            PollOutput::Data(p) => return Output::ApplicationData(p),
            PollOutput::BufferTooSmall { needed } => return Output::BufferTooSmall { needed },
            PollOutput::None(b) => b,
        };

        self.maybe_schedule_handshake_ack(now);

        match self.poll_packet_tx(buf) {
            PollOutput::Data(p) => {
                if self.is_client {
                    self.timers.start_handshake(now);
                }
                self.timers.flight_sent(now);
                return Output::Packet(p);
            }
            PollOutput::BufferTooSmall { needed } => return Output::BufferTooSmall { needed },
            PollOutput::None(_) => {}
        }

        if self.close_notify_sequence.is_some() && !self.close_notify_reported {
            self.close_notify_reported = true;
            return Output::CloseNotify;
        }

        if self.fast_retry == FastRetry::Pending {
            // A contiguous prefix may just be the first of several ACK datagrams.
            self.fast_retry = FastRetry::Waiting(deadline(
                now,
                (self.timers.rto() / 4).max(Duration::from_nanos(1)),
            ));
        }
        let next_timeout = self.poll_timeout(now);

        Output::Timeout(next_timeout)
    }

    fn poll_app_data<'a>(&mut self, buf: &'a mut [u8]) -> PollOutput<'a> {
        if !self.release_app_data {
            return PollOutput::None(buf);
        }

        let mut unhandled = self
            .queue_rx
            .iter()
            .flat_map(|i| i.records().iter())
            .filter(|r| r.record().content_type == ContentType::ApplicationData)
            .skip_while(|r| r.is_handled());

        let Some(next) = unhandled.next() else {
            return PollOutput::None(buf);
        };

        let record_buffer = next.buffer();
        let fragment = next.record().fragment(record_buffer);
        let len = fragment.len();

        if len > buf.len() {
            return PollOutput::BufferTooSmall { needed: len };
        }

        buf[..len].copy_from_slice(fragment);
        next.set_handled();

        PollOutput::Data(&buf[..len])
    }

    fn purge_handled_queue_rx(&mut self) {
        while let Some(peek) = self.queue_rx.front() {
            let fully_handled = peek.records().iter().all(|r| r.is_handled());

            if fully_handled {
                let incoming = self.queue_rx.pop_front().unwrap();
                incoming
                    .into_records()
                    .for_each(|r| self.buffers_free.push(r.into_buffer()));
            } else {
                break;
            }
        }
    }

    fn poll_packet_tx<'a>(&mut self, buf: &'a mut [u8]) -> PollOutput<'a> {
        let Some(p) = self.queue_tx.front() else {
            return PollOutput::None(buf);
        };

        if p.len() > buf.len() {
            return PollOutput::BufferTooSmall { needed: p.len() };
        }

        let p = self
            .queue_tx
            .pop_front()
            .expect("queue front checked above");
        let len = p.len();
        buf[..len].copy_from_slice(&p);

        PollOutput::Data(&buf[..len])
    }

    fn append_capacity(&self) -> usize {
        if self.datagram_slots == 0 {
            return 0;
        }
        self.queue_tx
            .back()
            .map_or(0, |b| self.config.mtu().saturating_sub(b.len()))
    }

    fn has_tx_capacity(&self) -> bool {
        self.queue_tx.len() < self.config.max_queue_tx()
    }

    fn poll_timeout(&self, now: Instant) -> Instant {
        // Polling has drained queue_tx. Resume encryption in the fallible timeout handler.
        if self.pending_ack.is_some()
            || self.pending_key_update().is_some()
            || (self.release_app_data && !self.queued_data.is_empty() && !self.response_pending())
        {
            return now;
        }
        let mut timeout = self.timers.poll_timeout(now);
        if let FastRetry::Waiting(at) = self.fast_retry {
            timeout = timeout.min(at);
        }

        if let Some(deadline) = self.handshake_ack_deadline {
            timeout = timeout.min(deadline.at());
        }

        timeout
    }

    pub fn flight_begin(&mut self, flight_no: u8) {
        debug!("Begin flight {}", flight_no);
        self.timers.begin_flight(&mut self.rng);
        self.flight_clear_resends();
        self.fast_retry = FastRetry::Ready;
    }

    pub fn flight_stop_resend_timers(&mut self) {
        debug!("Stop flight timeout");
        self.fast_retry = FastRetry::Used;
        self.timers.stop_flight();
    }

    fn flight_clear_resends(&mut self) {
        self.fast_retry = FastRetry::Used;
        self.key_update_in_flight = false;
        for entry in self.flight_saved_records.drain(..) {
            self.buffers_free.push(entry.fragment);
        }
    }

    pub fn flight_resend(&mut self, reason: &str) -> Result<(), Error> {
        self.resend_prefix(reason, self.flight_saved_records.len())
    }

    fn fast_resend(&mut self, end: usize) -> Result<(), Error> {
        self.fast_retry = FastRetry::Used;
        if self.timers.request_resend(&mut self.rng) {
            // No later timer retry can recover a missing suffix on the last attempt.
            if self.timers.has_retries_left() {
                self.resend_prefix("partial handshake ACK", end)?;
            } else {
                self.flight_resend("last retry after partial handshake ACK")?;
            }
        }
        Ok(())
    }

    fn resend_prefix(&mut self, reason: &str, end: usize) -> Result<(), Error> {
        debug!("Resending flight due to {}", reason);
        // Check before moving or sending the flight so exhaustion retains every
        // saved record and its history, including records already ACKed.
        if self.flight_saved_records[..end].iter().any(|entry| {
            !entry.acked
                && entry.epoch >= 2
                && entry.fragment.len() - entry.fragment_len >= MAX_PREVIOUS_TRANSMISSIONS * 8
        }) {
            return Err(Error::TransmitHistoryFull);
        }
        let mut records = mem::take(&mut self.flight_saved_records);

        // Mark the current last datagram as "sealed" so resent records
        // go into fresh datagrams. Without this, can_append would pack
        // resent records into the same datagram as the original flight,
        // which causes duplicate handshake fragments at the receiver.
        self.datagram_slots = 0;

        for entry in &mut records[..end] {
            // Selective retransmission: skip records that have been ACKed
            if entry.acked {
                continue;
            }

            if entry.epoch == 0 {
                // Capture the sequence number the retransmitted record will use
                let new_seq = self.sequence_epoch_0.sequence_number;
                self.create_plaintext_record(entry.content_type, false, |fragment| {
                    fragment.extend_from_slice(entry.fragment());
                })?;
                entry.send_seq = new_seq;
            } else {
                // Capture the sequence number the retransmitted record will use
                let new_seq = if entry.epoch == 2 {
                    self.hs_send_seq
                } else if self.prev_app_send_keys.is_some()
                    && entry.epoch == self.prev_app_send_epoch
                {
                    self.prev_app_send_seq
                } else {
                    self.app_send_seq
                };
                self.create_ciphertext_record(
                    entry.content_type,
                    entry.epoch,
                    false,
                    |fragment| {
                        fragment.extend_from_slice(entry.fragment());
                    },
                )?;
                // ACKs may name any transmission of a protected handshake
                // record (RFC 9147 section 7.2).
                entry
                    .fragment
                    .extend_from_slice(&entry.send_seq.to_be_bytes());
                entry.send_seq = new_seq;
            }
        }

        self.flight_saved_records = records;

        Ok(())
    }

    pub fn has_complete_handshake(&self, wanted: MessageType) -> bool {
        let prefix = message_prefix(&self.queue_rx, self.peer_handshake_seq_no);
        is_complete_message(&prefix) && prefix[0].0.header.msg_type == wanted
    }

    pub fn next_handshake(
        &mut self,
        wanted: MessageType,
        defragment_buffer: &mut Buf,
    ) -> Result<Option<Handshake>, InternalError> {
        self.next_handshake_with_options(wanted, defragment_buffer, false)
    }

    pub(crate) fn next_client_hello_for_auto_sense(
        &mut self,
        defragment_buffer: &mut Buf,
    ) -> Result<Option<Handshake>, InternalError> {
        self.next_handshake_with_options(MessageType::ClientHello, defragment_buffer, true)
    }

    fn next_handshake_with_options(
        &mut self,
        wanted: MessageType,
        defragment_buffer: &mut Buf,
        allow_unknown_client_hello_suites: bool,
    ) -> Result<Option<Handshake>, InternalError> {
        if !self.has_complete_handshake(wanted) {
            return Ok(None);
        }

        let fragments = message_prefix(&self.queue_rx, self.peer_handshake_seq_no);
        let first = fragments[0].0;

        let handshake = if allow_unknown_client_hello_suites {
            Handshake::defragment_allow_unknown_client_hello_suites(
                fragments.into_iter(),
                defragment_buffer,
                self.cipher_suite,
                Some(&mut self.transcript),
            )
        } else {
            Handshake::defragment(
                fragments.into_iter(),
                defragment_buffer,
                self.cipher_suite,
                Some(&mut self.transcript),
            )
        };
        if first.is_handled() {
            discard_message(&self.queue_rx, self.peer_handshake_seq_no);
        }

        handshake.map(Some)
    }

    /// Like `next_handshake` but does NOT update the transcript hash.
    /// Used for post-handshake messages like KeyUpdate.
    pub fn next_handshake_no_transcript(
        &mut self,
        wanted: MessageType,
        defragment_buffer: &mut Buf,
    ) -> Result<Option<Handshake>, InternalError> {
        if !self.has_complete_handshake(wanted) {
            return Ok(None);
        }

        let fragments = message_prefix(&self.queue_rx, self.peer_handshake_seq_no);
        let first = fragments[0].0;

        let handshake = Handshake::defragment(
            fragments.into_iter(),
            defragment_buffer,
            self.cipher_suite,
            None, // no transcript update
        );
        if first.is_handled() {
            discard_message(&self.queue_rx, self.peer_handshake_seq_no);
        }
        let handshake = handshake?;

        // A reordered KeyUpdate must not be ACKed with the initial handshake.
        // Track a post-handshake record only once its last message is consumed.
        for record in self.queue_rx.iter().flat_map(|i| i.records().iter()) {
            let seq = record.record().sequence;
            if seq.epoch >= 3
                && record.is_handled()
                && record
                    .handshakes()
                    .iter()
                    .any(|h| h.header.message_seq == self.peer_handshake_seq_no)
            {
                let _ = self
                    .received_record_numbers
                    .try_push((seq.epoch as u64, seq.sequence_number));
            }
        }

        Ok(Some(handshake))
    }

    /// Advance the expected peer handshake sequence number.
    ///
    /// Must be called by the caller of `next_handshake` / `next_handshake_no_transcript`
    /// AFTER all validation of the handshake body succeeds. This prevents stale
    /// retransmissions from advancing the counter before validation can reject them.
    pub fn advance_peer_handshake_seq(&mut self) {
        self.peer_handshake_seq_no += 1;
    }

    /// Create a DTLSPlaintext record (epoch 0, unencrypted).
    pub fn create_plaintext_record<F>(
        &mut self,
        content_type: ContentType,
        save_fragment: bool,
        f: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut Buf),
    {
        let mut fragment = self.buffers_free.pop();
        f(&mut fragment);

        let current_seq = self.sequence_epoch_0.sequence_number;

        if save_fragment {
            let mut clone = self.buffers_free.pop();
            clone.extend_from_slice(&fragment);
            self.flight_saved_records.push(Entry {
                content_type,
                epoch: 0,
                send_seq: current_seq,
                fragment_len: fragment.len(),
                fragment: clone,
                acked: false,
            });
        }

        let record_wire_len = Dtls13Record::PLAINTEXT_HEADER_LEN + fragment.len();

        let can_append = record_wire_len <= self.append_capacity();

        if !can_append && self.queue_tx.len() >= self.config.max_queue_tx() {
            warn!(
                "Transmit queue full (max {}): {:?}",
                self.config.max_queue_tx(),
                self.queue_tx
            );
            return Err(Error::TransmitQueueFull);
        }

        let sequence = self.sequence_epoch_0;

        let record = Dtls13Record {
            content_type,
            sequence,
            length: fragment.len() as u16,
            fragment_range: 0..fragment.len(),
        };

        if self.sequence_epoch_0.sequence_number >= MAX_SEQUENCE_NUMBER {
            return Err(Error::CryptoError(
                CryptoError::Epoch0SequenceNumberExhausted,
            ));
        }
        self.sequence_epoch_0.sequence_number += 1;

        if can_append {
            let last = self.queue_tx.back_mut().unwrap();
            record.serialize(&fragment, last);
        } else {
            self.datagram_slots = MAX_RECORDS_PER_DATAGRAM;
            let mut buffer = self.buffers_free.pop();
            buffer.clear();
            record.serialize(&fragment, &mut buffer);
            self.queue_tx.push_back(buffer);
        }
        self.datagram_slots -= 1;

        self.buffers_free.push(fragment);

        Ok(())
    }

    /// Create a DTLSCiphertext record (epoch >= 2, encrypted).
    ///
    /// The plaintext fragment is wrapped as DTLSInnerPlaintext:
    /// `content || content_type(1) || zeros*` before AEAD encryption.
    pub fn create_ciphertext_record<F>(
        &mut self,
        content_type: ContentType,
        epoch: u16,
        save_fragment: bool,
        f: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&mut Buf),
    {
        let mut fragment = self.buffers_free.pop();
        f(&mut fragment);

        // Determine sequence number for this record
        let seq = if epoch == 2 {
            self.hs_send_seq
        } else if self.prev_app_send_keys.is_some() && epoch == self.prev_app_send_epoch {
            self.prev_app_send_seq
        } else {
            self.app_send_seq
        };

        if save_fragment {
            let mut clone = self.buffers_free.pop();
            clone.extend_from_slice(&fragment);
            self.flight_saved_records.push(Entry {
                content_type,
                epoch,
                send_seq: seq,
                fragment_len: fragment.len(),
                fragment: clone,
                acked: false,
            });
        }

        // Build DTLSInnerPlaintext: content || content_type(1)
        // (no zero padding for now)
        fragment.push(content_type.as_u8());

        let suite = self.suite_provider();
        let tag_len = suite.tag_len();

        // Get the send keys for this epoch
        let keys = if epoch == 2 {
            self.hs_send_keys.as_mut()
        } else if self.prev_app_send_keys.is_some() && epoch == self.prev_app_send_epoch {
            self.prev_app_send_keys.as_mut()
        } else {
            self.app_send_keys.as_mut()
        };

        let Some(keys) = keys else {
            return Err(Error::CryptoError(CryptoError::SendKeysNotAvailable {
                epoch,
            }));
        };

        // Construct the nonce: iv XOR padded_seq
        let nonce = Nonce::xor(&keys.iv, seq);

        // Build the unified header for AAD
        // Always use S=1 (2-byte seq) and L=1 (length present)
        let epoch_bits = (epoch & 0x03) as u8;
        let flags: u8 = 0b0010_0000
            | 0b0000_1000 // S=1
            | 0b0000_0100 // L=1
            | epoch_bits;

        let ciphertext_len = fragment.len() + tag_len;

        let mut header_buf = [0u8; 5];
        header_buf[0] = flags;
        header_buf[1..3].copy_from_slice(&(seq as u16).to_be_bytes());
        header_buf[3..5].copy_from_slice(&(ciphertext_len as u16).to_be_bytes());

        let aad = Aad::new_dtls13(&header_buf);

        // Save sn_key before losing mutable borrow of keys
        let mut sn_key = [0u8; 32];
        let sn_key_len = keys.sn_key.len();
        sn_key[..sn_key_len].copy_from_slice(&keys.sn_key);

        // Encrypt in place (appends tag)
        keys.cipher
            .encrypt(&mut fragment, aad, nonce)
            .map_err(Error::CryptoError)?;

        // Record number encryption (RFC 9147 Section 4.2.3):
        // mask = AES-ECB(sn_key, ciphertext_sample)
        // XOR mask[0..2] over the sequence number bytes in the header
        let sn_mask = if fragment.len() >= 16 {
            // unwrap: we checked length >= 16
            let ciphertext_sample: [u8; 16] = fragment[..16].try_into().unwrap();
            suite.encrypt_sn(&sn_key[..sn_key_len], &ciphertext_sample)
        } else {
            [0u8; 16] // degenerate case: no masking if ciphertext too short
        };

        // Unified header: flags(1) + seq(2) + length(2) = 5 bytes
        let record_wire_len = 5 + fragment.len();

        let can_append = record_wire_len <= self.append_capacity();

        if !can_append && self.queue_tx.len() >= self.config.max_queue_tx() {
            warn!(
                "Transmit queue full (max {}): {:?}",
                self.config.max_queue_tx(),
                self.queue_tx
            );
            return Err(Error::TransmitQueueFull);
        }

        // Build the record for serialization
        let record = Dtls13Record {
            content_type: ContentType::ApplicationData,
            sequence: Sequence {
                epoch,
                sequence_number: seq,
            },
            length: fragment.len() as u16,
            fragment_range: 0..fragment.len(),
        };

        // Increment send sequence, guarding against 48-bit overflow (RFC 9147 §4.2)
        if epoch == 2 {
            if self.hs_send_seq >= MAX_SEQUENCE_NUMBER {
                return Err(Error::CryptoError(
                    CryptoError::SendSequenceNumberExhausted { epoch },
                ));
            }
            self.hs_send_seq += 1;
        } else if self.prev_app_send_keys.is_some() && epoch == self.prev_app_send_epoch {
            if self.prev_app_send_seq >= MAX_SEQUENCE_NUMBER {
                return Err(Error::CryptoError(
                    CryptoError::SendSequenceNumberExhausted { epoch },
                ));
            }
            self.prev_app_send_seq += 1;
        } else {
            if self.app_send_seq >= MAX_SEQUENCE_NUMBER {
                return Err(Error::CryptoError(
                    CryptoError::SendSequenceNumberExhausted { epoch },
                ));
            }
            self.app_send_seq += 1;

            // Track AEAD encryptions on current application keys
            if epoch >= 3 {
                self.app_send_record_count += 1;
                // Every encryption counts, but only application data starts an
                // update. A KeyUpdate and its ACKs can reach a small limit by
                // themselves, which would keep an idle connection rekeying.
                if self.app_send_record_count >= self.aead_encryption_threshold
                    && content_type == ContentType::ApplicationData
                    && !self.peer_write_closed()
                {
                    self.pending_key_update
                        .get_or_insert(KeyUpdateRequest::UpdateRequested);
                }
            }
        }

        if can_append {
            let last = self.queue_tx.back_mut().unwrap();
            let header_start = last.len();
            record.serialize(&fragment, last);
            // Apply record number encryption: XOR mask over seq bytes
            // Seq bytes are at offset header_start+1..header_start+3
            last[header_start + 1] ^= sn_mask[0];
            last[header_start + 2] ^= sn_mask[1];
        } else {
            self.datagram_slots = MAX_RECORDS_PER_DATAGRAM;
            let mut buffer = self.buffers_free.pop();
            buffer.clear();
            record.serialize(&fragment, &mut buffer);
            // Apply record number encryption: XOR mask over seq bytes
            buffer[1] ^= sn_mask[0];
            buffer[2] ^= sn_mask[1];
            self.queue_tx.push_back(buffer);
        }
        self.datagram_slots -= 1;

        self.buffers_free.push(fragment);

        Ok(())
    }

    /// Create a handshake message and wrap it in a DTLS record.
    pub fn create_handshake<F>(&mut self, msg_type: MessageType, f: F) -> Result<(), Error>
    where
        F: FnOnce(&mut Buf, &mut Self) -> Result<(), Error>,
    {
        let mut body_buffer = self.buffers_free.pop();

        f(&mut body_buffer, self)?;

        let handshake_header = Header {
            msg_type,
            length: body_buffer.len() as u32,
            message_seq: self.next_handshake_seq_no,
            fragment_offset: 0,
            fragment_length: body_buffer.len() as u32,
        };

        // Write TLS 1.3 transcript: msg_type(1) + length(3) + body (no DTLS framing)
        self.transcript.push(msg_type.as_u8());
        self.transcript
            .extend_from_slice(&handshake_header.length.to_be_bytes()[1..]);
        self.transcript
            .extend_from_slice(&body_buffer[..handshake_header.length as usize]);

        self.next_handshake_seq_no += 1;

        let epoch = epoch_for_message(msg_type);
        let total_len = body_buffer.len();
        let mut offset: usize = 0;

        let handshake_header_len = 12usize;
        let tag_len = if epoch >= 2 {
            self.suite_provider().tag_len()
        } else {
            0
        };
        // Per-record protection overhead on the wire: tag + 1 byte inner
        // content type (the DTLS 1.3 record protection layer's expansion).
        let protection_overhead = if epoch >= 2 { tag_len + 1 } else { 0 };

        while offset < total_len || (total_len == 0 && offset == 0) {
            let available_in_current = self.append_capacity();

            let record_header_len = if epoch == 0 {
                Dtls13Record::PLAINTEXT_HEADER_LEN
            } else {
                5 // unified header: flags(1) + seq(2) + length(2)
            };

            let fixed_overhead = record_header_len + handshake_header_len + protection_overhead;

            let available_for_body = if available_in_current > fixed_overhead {
                available_in_current - fixed_overhead
            } else {
                self.config.mtu().saturating_sub(fixed_overhead)
            };

            let remaining_body_bytes = total_len.saturating_sub(offset);

            let chunk_len = if total_len == 0 {
                0
            } else {
                remaining_body_bytes.min(available_for_body)
            };

            let frag_range = if chunk_len == 0 {
                0..0
            } else {
                offset..offset + chunk_len
            };

            let frag_handshake = Handshake {
                header: Header {
                    msg_type,
                    length: handshake_header.length,
                    message_seq: handshake_header.message_seq,
                    fragment_offset: offset as u32,
                    fragment_length: chunk_len as u32,
                },
                body: Body::Fragment(frag_range),
                handled: AtomicBool::new(false),
            };

            if epoch == 0 {
                self.create_plaintext_record(ContentType::Handshake, true, |fragment| {
                    frag_handshake.serialize(&body_buffer, fragment);
                })?;
            } else {
                self.create_ciphertext_record(ContentType::Handshake, epoch, true, |fragment| {
                    frag_handshake.serialize(&body_buffer, fragment);
                })?;
            }

            if total_len == 0 {
                break;
            }

            offset += chunk_len;
        }

        self.buffers_free.push(body_buffer);

        Ok(())
    }

    /// Release application data from the incoming queue.
    ///
    /// Also clears handshake receive keys to prevent epoch collision:
    /// after 3+ KeyUpdates the app recv epoch's low 2 bits can match
    /// the handshake epoch (2), causing records to be routed to stale
    /// handshake keys instead of the correct application keys.
    pub fn release_application_data(&mut self) {
        // The client's final flight implicitly acknowledges the server flight.
        // Do not carry its partial ACK batches into post-handshake messages.
        self.received_record_numbers.clear();
        self.pending_ack = None;
        self.handshake_ack_deadline = None;
        self.release_app_data = true;
        self.hs_recv_keys = None;
        self.timers.finish_handshake();
    }

    pub fn release_application_data_retaining_handshake_keys(&mut self) {
        self.flight_clear_resends();
        self.release_app_data = true;
        self.timers.finish_handshake();
    }

    /// Whether a close_notify alert has been received from the peer.
    pub fn close_notify_received(&self) -> bool {
        self.close_notify_sequence.is_some()
    }

    fn peer_write_closed(&self) -> bool {
        self.close_notify_sequence.is_some_and(|seq| seq.epoch >= 3)
    }

    fn receive_close_notify(&mut self, sequence: Sequence) {
        self.close_notify_sequence.get_or_insert(sequence);
        if !self.peer_write_closed() {
            return;
        }
        // An authenticated application-epoch close leaves our write half open,
        // but the peer can no longer ACK a KeyUpdate or the client's Finished.
        if self.release_app_data {
            self.timers.stop_flight();
            self.flight_clear_resends();
        }
        if self.pending_key_update == Some(KeyUpdateRequest::UpdateRequested) {
            self.pending_key_update = None;
        }
    }

    fn response_pending(&self) -> bool {
        self.pending_key_update == Some(KeyUpdateRequest::UpdateNotRequested)
    }

    pub fn send_application_data(&mut self, data: &[u8]) -> Result<(), Error> {
        if !self.release_app_data || self.response_pending() || !self.queued_data.is_empty() {
            self.queued_data.push_back(data.to_buf());
            return self.flush_queued_data();
        }
        self.write_application_data(data)
    }

    fn write_application_data(&mut self, data: &[u8]) -> Result<(), Error> {
        self.create_ciphertext_record(
            ContentType::ApplicationData,
            self.app_send_epoch(),
            false,
            |body| body.extend_from_slice(data),
        )
    }

    pub fn flush_queued_data(&mut self) -> Result<(), Error> {
        if !self.release_app_data || self.response_pending() {
            return Ok(());
        }
        while self.has_tx_capacity()
            && let Some(data) = self.queued_data.pop_front()
        {
            self.write_application_data(&data)?;
        }
        Ok(())
    }

    /// Return false while a required response, earlier writes or the alert are deferred.
    pub fn flush_before_close(&mut self) -> Result<bool, Error> {
        if !self.queued_data.is_empty() && self.response_pending() {
            self.maybe_send_key_update()?;
        }
        self.flush_queued_data()?;
        if !self.queued_data.is_empty() || !self.has_tx_capacity() {
            return Ok(false);
        }
        self.create_ciphertext_record(ContentType::Alert, self.app_send_epoch(), false, |body| {
            body.extend_from_slice(&[1, 0]); // warning, close_notify
        })?;
        self.cancel_flights();
        Ok(true)
    }

    pub fn alert_waiting_for_capacity(&self) -> bool {
        self.queued_data.is_empty() && !self.write_closed
    }

    /// Whether a received close_notify still needs to be surfaced.
    pub fn close_notify_pending(&self) -> bool {
        self.close_notify_sequence.is_some() && !self.close_notify_reported
    }

    /// Whether close-related output remains to be polled.
    pub fn has_pending_close_output(&self) -> bool {
        !self.queue_tx.is_empty() || self.close_notify_pending()
    }

    /// Cancel in-flight retransmissions without clearing the transmit queue.
    /// Used by close() to stop retransmitting control records while still
    /// allowing the queued close_notify alert to be sent.
    fn cancel_flights(&mut self) {
        self.write_closed = true;
        self.pending_key_update = None;
        self.flight_clear_resends();
        self.timers.stop();
        self.handshake_ack_deadline = None;
        self.pending_ack = None;
        self.received_record_numbers.clear();
    }

    /// Abort the connection: flush all queued output, retransmission state, and
    /// disable timers so that no further packets are emitted.
    pub fn abort(&mut self) {
        self.queue_tx.clear();
        self.queued_data.clear();
        self.cancel_flights();
    }

    fn ack_processed_records(&mut self, incoming: &Incoming) -> Result<(), Error> {
        // A selective retry of the client's final flight may omit Finished.
        // ACK the new record numbers without processing the messages twice.
        let mut needs_ack = false;
        for record in incoming.records().iter() {
            let seq = record.record().sequence;
            let needs_response =
                seq.epoch >= 3 || (seq.epoch == 2 && !self.is_client && self.release_app_data);
            // The record may also contain fresh messages, which are ACKed
            // once they have been processed.
            let already_processed = record
                .handshakes()
                .iter()
                .all(|h| h.header.message_seq < self.peer_handshake_seq_no);
            if needs_response
                && record.record().content_type == ContentType::Handshake
                && already_processed
            {
                let recorded = self
                    .received_record_numbers
                    .try_push((seq.epoch as u64, seq.sequence_number))
                    .is_ok();
                needs_ack |= recorded;
            }
        }
        if needs_ack {
            self.send_ack()?;
        }
        Ok(())
    }

    /// Send an ACK record listing received handshake record numbers.
    ///
    /// ACK format: record_numbers_length(2) + N * (epoch(8) + sequence(8))
    pub fn send_ack(&mut self) -> Result<(), Error> {
        self.send_ack_records(PendingAck::Immediate)
    }

    fn send_ack_records(&mut self, pending: PendingAck) -> Result<(), Error> {
        if self.write_closed {
            self.received_record_numbers.clear();
            return Ok(());
        }
        if self.received_record_numbers.is_empty() {
            return Ok(());
        }
        if self.config.max_queue_tx() == 0 {
            return Err(Error::TransmitQueueFull);
        }
        let epoch = if self.app_send_keys.is_some() {
            self.app_send_epoch
        } else {
            2
        };

        // Unified header + inner content type + AEAD tag + ACK vector length.
        // Config's minimum MTU (64) always leaves room for at least one entry.
        let overhead = 5 + 1 + self.suite_provider().tag_len() + 2;
        let max_entries = (self.config.mtu() - overhead) / 16;
        let mut offset = match pending {
            PendingAck::Partial { offset } => offset,
            PendingAck::Immediate => 0,
        };
        let mut entries = mem::take(&mut self.received_record_numbers);
        let mut result = Ok(());
        for chunk in entries[offset..].chunks(max_entries) {
            if !self.has_tx_capacity() {
                break;
            }
            result = self.create_ciphertext_record(ContentType::Ack, epoch, false, |fragment| {
                let len = (chunk.len() * 16) as u16;
                fragment.extend_from_slice(&len.to_be_bytes());
                for &(ep, seq) in chunk {
                    fragment.extend_from_slice(&ep.to_be_bytes());
                    fragment.extend_from_slice(&seq.to_be_bytes());
                }
            });
            if result.is_err() {
                break;
            }
            offset += chunk.len();
        }
        self.pending_ack = match pending {
            PendingAck::Partial { .. } => {
                (offset < entries.len()).then_some(PendingAck::Partial { offset })
            }
            PendingAck::Immediate => {
                entries.drain(..offset);
                (!entries.is_empty()).then_some(PendingAck::Immediate)
            }
        };
        self.received_record_numbers = entries;
        result
    }

    /// Process an incoming ACK record, marking acknowledged flight entries.
    fn process_ack(&mut self, ack_data: &[u8]) -> Result<(), Error> {
        if ack_data.len() < 2 {
            return Ok(());
        }

        let record_numbers_len = u16::from_be_bytes([ack_data[0], ack_data[1]]) as usize;
        let entries_data = &ack_data[2..];

        if entries_data.len() != record_numbers_len || !record_numbers_len.is_multiple_of(16) {
            return Ok(());
        }

        let mut progress = false;
        let num_entries = record_numbers_len / 16;
        for i in 0..num_entries {
            let offset = i * 16;
            if offset + 16 > entries_data.len() {
                break;
            }
            let ack_epoch = u64::from_be_bytes(
                // unwrap: bounds checked above
                entries_data[offset..offset + 8].try_into().unwrap(),
            );
            let ack_seq = u64::from_be_bytes(
                // unwrap: bounds checked above
                entries_data[offset + 8..offset + 16].try_into().unwrap(),
            );

            // Mark matching flight entries as acknowledged
            for entry in &mut self.flight_saved_records {
                if entry.epoch as u64 == ack_epoch && entry.was_sent_as(ack_seq) {
                    progress |= !entry.acked && entry.epoch == 2;
                    entry.acked = true;
                }
            }
        }

        if progress {
            // Protected handshake progress implicitly acknowledges ServerHello
            // (RFC 9147 section 7).
            for entry in &mut self.flight_saved_records {
                if entry.epoch == 0 {
                    entry.acked = true;
                }
            }
        }

        // If all epoch-2 records in the flight are ACKed, stop retransmitting.
        // This happens when the peer ACKs our handshake flight.
        let has_epoch2 = self.flight_saved_records.iter().any(|e| e.epoch == 2);
        let all_epoch2_acked = self
            .flight_saved_records
            .iter()
            .filter(|e| e.epoch == 2)
            .all(|e| e.acked);
        if has_epoch2 && all_epoch2_acked {
            debug!("Handshake flight ACKed; stopping retransmission");
            self.timers.stop_flight();
            self.flight_clear_resends();
        } else if progress && self.fast_retry != FastRetry::Used {
            // Only holes below the highest acknowledged record demonstrate loss.
            let records = &self.flight_saved_records;
            let last = records
                .iter()
                .rposition(|e| e.acked && e.epoch == 2)
                .expect("progress acknowledged an epoch-2 record");
            if records[..last].iter().any(|e| !e.acked) {
                self.fast_resend(last)?;
            } else if self.fast_retry == FastRetry::Ready {
                self.fast_retry = FastRetry::Pending;
            }
        }

        // Rotate send keys only after the peer ACKs our KeyUpdate. Until then,
        // application data continues on the old/current application epoch.
        if self.key_update_in_flight
            && !self.flight_saved_records.is_empty()
            && self.flight_saved_records.iter().all(|e| e.acked)
        {
            debug!("KeyUpdate ACKed; rotating send keys");
            self.update_send_keys()?;
            self.prev_app_send_keys = None;
            self.flight_clear_resends();
            self.timers.stop_flight();
        }

        Ok(())
    }

    // =========================================================================
    // Handshake ACK Scheduling (RFC 9147 Section 7)
    // =========================================================================

    /// Whether we're in the DTLS 1.3 handshake phase where ACK scheduling applies.
    ///
    /// The server may already have application keys while awaiting the client's
    /// certificate and Finished.
    fn handshake_in_progress(&self) -> bool {
        !self.write_closed && self.hs_send_keys.is_some() && !self.release_app_data
    }

    /// Check if there's a gap in the incoming handshake data that requires
    /// an immediate ACK to help the peer retransmit.
    fn has_gap_in_incoming_handshake(&self) -> bool {
        let seq = self.peer_handshake_seq_no;
        let prefix = message_prefix(&self.queue_rx, seq);
        if is_complete_message(&prefix) {
            return false;
        }
        let end = prefix.last().map_or(0, |(h, _)| fragment_end(h));

        // Anything past the prefix reveals the gap, including another message
        // when only the tail of this one is missing.
        unhandled_handshakes(&self.queue_rx)
            .any(|(h, _)| h.header.message_seq != seq || h.header.fragment_offset > end)
    }

    /// Schedule a handshake ACK if there are received records to acknowledge.
    fn maybe_schedule_handshake_ack(&mut self, now: Instant) {
        if !self.handshake_in_progress() {
            self.handshake_ack_deadline = None;
            return;
        }

        // Plaintext records are never ACKed, so a gap behind one must not arm a
        // zero-delay ACK. With nothing to send, it would rearm on every poll.
        if self.received_record_numbers.is_empty() || self.pending_ack.is_some() {
            return;
        }

        let at = match self.handshake_ack_deadline {
            Some(AckDeadline::Paced(_)) => return,
            Some(AckDeadline::Initial(at)) if at <= now => return,
            Some(AckDeadline::Initial(at)) => at,
            None => self.next_ack_deadline(now),
        };
        let at = if self.has_gap_in_incoming_handshake() {
            now
        } else {
            at
        };
        self.handshake_ack_deadline = Some(AckDeadline::Initial(at));
    }

    fn next_ack_deadline(&self, now: Instant) -> Instant {
        deadline(now, (self.timers.rto() / 4).max(Duration::from_nanos(1)))
    }

    /// Resume queued ACKs before starting another scheduled handshake ACK.
    fn maybe_flush_handshake_ack(&mut self, now: Instant) -> Result<(), Error> {
        let offset = match self.pending_ack.take() {
            Some(PendingAck::Immediate) => return self.send_ack(),
            Some(PendingAck::Partial { offset }) => offset,
            None => {
                if self.handshake_ack_deadline.is_none_or(|ack| now < ack.at()) {
                    return Ok(());
                }
                0
            }
        };

        self.handshake_ack_deadline = None;
        if !self.handshake_in_progress() || self.received_record_numbers.is_empty() {
            return Ok(());
        }
        self.send_ack_records(PendingAck::Partial { offset })?;

        // Pace from the last batch so a persistent gap cannot cause a busy loop.
        if self.pending_ack.is_none() {
            self.handshake_ack_deadline = Some(AckDeadline::Paced(self.next_ack_deadline(now)));
        }
        Ok(())
    }

    /// Pop a buffer from the buffer pool for temporary use
    pub(crate) fn pop_buffer(&mut self) -> Buf {
        self.buffers_free.pop()
    }

    /// Return a buffer to the buffer pool
    pub(crate) fn push_buffer(&mut self, buf: Buf) {
        self.buffers_free.push(buf);
    }

    // =========================================================================
    // Key Schedule
    // =========================================================================

    fn hmac(&self) -> &dyn HmacProvider {
        self.config.crypto_provider().hmac_provider
    }

    fn hash_algorithm(&self) -> HashAlgorithm {
        // unwrap: cipher_suite must be set before key schedule operations
        self.cipher_suite.unwrap().hash_algorithm()
    }

    fn suite_provider(&self) -> &'static dyn SupportedDtls13CipherSuite {
        let suite = self.cipher_suite.unwrap();
        *self
            .config
            .crypto_provider()
            .dtls13_cipher_suites
            .iter()
            .find(|cs| cs.suite() == suite)
            .expect("cipher suite not found in provider")
    }

    /// Derive the early secret: HKDF-Extract(0, 0) [no PSK support]
    pub fn derive_early_secret(&mut self) -> Result<Buf, Error> {
        let hash = self.hash_algorithm();
        let hash_len = hash.output_len();
        let zeros = [0u8; 48];
        let zeros = &zeros[..hash_len];
        let mut early_secret = self.buffers_free.pop();
        prf_hkdf::hkdf_extract(self.hmac(), hash, zeros, zeros, &mut early_secret)
            .map_err(Error::CryptoError)?;
        Ok(early_secret)
    }

    /// Derive handshake secrets from ECDHE shared secret + transcript hash through ServerHello.
    ///
    /// Returns (client_handshake_traffic_secret, server_handshake_traffic_secret, handshake_secret)
    pub fn derive_handshake_secrets(
        &mut self,
        shared_secret: &[u8],
    ) -> Result<(Buf, Buf, Buf), Error> {
        // Call derive_early_secret first (needs &mut self) before borrowing hmac
        let early_secret = self.derive_early_secret()?;
        let mut handshake_secret = self.buffers_free.pop();
        let mut c_hs_traffic = self.buffers_free.pop();
        let mut s_hs_traffic = self.buffers_free.pop();

        let hash = self.hash_algorithm();
        let hash_len = hash.output_len();
        let hmac = self.hmac();

        // Derive-Secret(early_secret, "derived", "")
        let empty_hash = self.transcript_hash_of(b"");
        let mut derived = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            &early_secret,
            b"derived",
            &empty_hash,
            &mut derived,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        // handshake_secret = HKDF-Extract(derived, shared_secret)
        prf_hkdf::hkdf_extract(hmac, hash, &derived, shared_secret, &mut handshake_secret)
            .map_err(Error::CryptoError)?;

        // Get transcript hash up to and including ServerHello
        let mut transcript_hash = Buf::new();
        self.transcript_hash(&mut transcript_hash);

        // client_handshake_traffic_secret
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            &handshake_secret,
            b"c hs traffic",
            &transcript_hash,
            &mut c_hs_traffic,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        // server_handshake_traffic_secret
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            &handshake_secret,
            b"s hs traffic",
            &transcript_hash,
            &mut s_hs_traffic,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        self.buffers_free.push(early_secret);
        Ok((c_hs_traffic, s_hs_traffic, handshake_secret))
    }

    /// Install handshake keys (epoch 2) from the traffic secrets.
    pub fn install_handshake_keys(
        &mut self,
        client_traffic_secret: &Buf,
        server_traffic_secret: &Buf,
    ) -> Result<(), Error> {
        let (send_secret, recv_secret) = if self.is_client {
            (client_traffic_secret, server_traffic_secret)
        } else {
            (server_traffic_secret, client_traffic_secret)
        };

        self.hs_send_keys = Some(self.derive_epoch_keys(send_secret)?);
        self.hs_recv_keys = Some(self.derive_epoch_keys(recv_secret)?);

        // Reset send sequence for epoch 2
        self.hs_send_seq = 0;

        Ok(())
    }

    /// Derive application secrets from transcript hash through server Finished.
    ///
    /// Returns (client_app_traffic_secret, server_app_traffic_secret)
    pub fn derive_application_secrets(
        &mut self,
        handshake_secret: &[u8],
    ) -> Result<(Buf, Buf), Error> {
        let mut exp_master = self.buffers_free.pop();
        let mut c_ap_traffic = self.buffers_free.pop();
        let mut s_ap_traffic = self.buffers_free.pop();
        let hash = self.hash_algorithm();
        let hash_len = hash.output_len();
        let hmac = self.hmac();

        // Derive-Secret(handshake_secret, "derived", "")
        let empty_hash = self.transcript_hash_of(b"");
        let mut derived = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            handshake_secret,
            b"derived",
            &empty_hash,
            &mut derived,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        // master_secret = HKDF-Extract(derived, 0)
        let zeros = [0u8; 48];
        let zeros = &zeros[..hash_len];
        let mut master_secret = Buf::new();
        prf_hkdf::hkdf_extract(hmac, hash, &derived, zeros, &mut master_secret)
            .map_err(Error::CryptoError)?;

        // Get transcript hash up to and including server Finished
        let mut transcript_hash = Buf::new();
        self.transcript_hash(&mut transcript_hash);

        // exporter_master_secret = Derive-Secret(master_secret, "exp master", transcript_hash)
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            &master_secret,
            b"exp master",
            &transcript_hash,
            &mut exp_master,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        // client_application_traffic_secret_0
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            &master_secret,
            b"c ap traffic",
            &transcript_hash,
            &mut c_ap_traffic,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        // server_application_traffic_secret_0
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            &master_secret,
            b"s ap traffic",
            &transcript_hash,
            &mut s_ap_traffic,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        // Store exporter master secret (deferred to avoid borrow conflict with hmac)
        self.exporter_master_secret = Some(exp_master);

        Ok((c_ap_traffic, s_ap_traffic))
    }

    /// Install application keys (epoch 3) from the traffic secrets.
    pub fn install_application_keys(
        &mut self,
        client_traffic_secret: &Buf,
        server_traffic_secret: &Buf,
    ) -> Result<(), Error> {
        let (send_secret, recv_secret) = if self.is_client {
            (client_traffic_secret, server_traffic_secret)
        } else {
            (server_traffic_secret, client_traffic_secret)
        };

        self.app_send_keys = Some(self.derive_epoch_keys(send_secret)?);

        let recv_keys = self.derive_epoch_keys(recv_secret)?;
        self.app_recv_keys.push(RecvEpochEntry {
            epoch: 3,
            keys: recv_keys,
            expected_recv_seq: 0,
            replay: ReplayWindow::new(),
        });

        self.app_send_epoch = 3;
        self.app_send_seq = 0;

        Ok(())
    }

    /// Derive the next application traffic secret from the current one.
    /// Per RFC 8446 Section 7.2: application_traffic_secret_N+1 =
    ///   HKDF-Expand-Label(application_traffic_secret_N, "traffic upd", "", Hash.length)
    fn derive_next_traffic_secret(&self, current: &Buf) -> Result<Buf, Error> {
        let hash = self.hash_algorithm();
        let hash_len = hash.output_len();
        let hmac = self.hmac();

        let mut next = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            current,
            b"traffic upd",
            &[],
            &mut next,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        Ok(next)
    }

    /// Rotate send keys: move current app send keys → prev, derive new ones.
    fn update_send_keys(&mut self) -> Result<(), Error> {
        let current_keys = self.app_send_keys.take().ok_or(Error::InvalidState(
            crate::InvalidStateError::NoCurrentAppSendKeysForKeyUpdate,
        ))?;

        let next_secret = self.derive_next_traffic_secret(&current_keys.traffic_secret)?;
        let new_keys = self.derive_epoch_keys(&next_secret)?;

        // Save old keys for retransmission
        self.prev_app_send_keys = Some(current_keys);
        self.prev_app_send_epoch = self.app_send_epoch;
        self.prev_app_send_seq = self.app_send_seq;

        // Install new keys
        self.app_send_keys = Some(new_keys);
        self.app_send_epoch += 1;
        self.app_send_seq = 0;
        self.app_send_record_count = 0;
        self.aead_encryption_threshold =
            jittered_aead_threshold(self.config.aead_encryption_limit(), &mut self.rng);
        self.pending_key_update = None;

        debug!("Send keys updated to epoch {}", self.app_send_epoch);

        Ok(())
    }

    /// Install new receive keys from the current recv epoch's traffic secret.
    /// Derives the next secret, creates keys, and adds a new RecvEpochEntry.
    /// Returns the new epoch number.
    pub fn update_recv_keys(&mut self) -> Result<u16, Error> {
        // Find the latest recv epoch entry
        let latest = self.app_recv_keys.last().ok_or(Error::InvalidState(
            crate::InvalidStateError::NoCurrentAppRecvKeysForKeyUpdate,
        ))?;

        let next_secret = self.derive_next_traffic_secret(&latest.keys.traffic_secret)?;
        let new_epoch = latest.epoch + 1;
        let new_keys = self.derive_epoch_keys(&next_secret)?;

        // Evict oldest if full
        if self.app_recv_keys.is_full() {
            self.app_recv_keys.remove(0);
        }

        self.app_recv_keys.push(RecvEpochEntry {
            epoch: new_epoch,
            keys: new_keys,
            expected_recv_seq: 0,
            replay: ReplayWindow::new(),
        });

        debug!("Recv keys updated to epoch {}", new_epoch);

        Ok(new_epoch)
    }

    /// Create and send a KeyUpdate handshake message.
    ///
    /// Send keys rotate only after an ACK. A response owed to a peer that
    /// has since closed its write half is sent once, without a retry timer.
    pub fn create_key_update(&mut self, request: KeyUpdateRequest) -> Result<(), Error> {
        let await_ack = !self.peer_write_closed();
        if await_ack {
            self.timers.begin_flight(&mut self.rng);
            self.flight_clear_resends();
        }

        let msg_seq = self.next_handshake_seq_no;

        let epoch = self.app_send_epoch;

        // Build the handshake message manually (12-byte DTLS header + 1-byte body)
        self.create_ciphertext_record(ContentType::Handshake, epoch, await_ack, |fragment| {
            // DTLS handshake header (12 bytes):
            // msg_type(1) + length(3) + message_seq(2) + fragment_offset(3) + fragment_length(3)
            fragment.push(MessageType::KeyUpdate.as_u8());
            fragment.extend_from_slice(&1u32.to_be_bytes()[1..]); // length = 1
            fragment.extend_from_slice(&msg_seq.to_be_bytes()); // message_seq
            fragment.extend_from_slice(&0u32.to_be_bytes()[1..]); // fragment_offset = 0
            fragment.extend_from_slice(&1u32.to_be_bytes()[1..]); // fragment_length = 1
            // Body: 1 byte
            fragment.push(request.as_u8());
        })?;

        self.next_handshake_seq_no += 1;
        self.key_update_in_flight = await_ack;

        debug!("KeyUpdate sent (request={request:?}) on epoch {epoch}, await_ack={await_ack}");

        Ok(())
    }

    /// Install send handshake keys for client flight (after receiving server Finished).
    /// Reset handshake state for a new ClientHello after HelloRetryRequest.
    pub fn reset_for_hello_retry(&mut self) {
        // Per RFC 9147, message_seq increments across HRR (CH1=0, HRR=0,
        // CH2=1, SH=1), so neither peer nor own handshake sequence numbers
        // are reset. Only reset epoch 2 record sequence (unused at HRR time).
        self.hs_send_seq = 0;
        self.handshake_ack_deadline = None;
        // Drain handled items so stale retransmissions with the same
        // message_seq can be accepted after the sequence number reset.
        self.queue_rx.retain(|item| !item.first().is_handled());
    }

    /// Derive epoch keys (cipher + IV + sn_key) from a traffic secret.
    fn derive_epoch_keys(&mut self, traffic_secret: &Buf) -> Result<EpochKeys, Error> {
        let mut sn_key = self.buffers_free.pop();
        let mut secret = self.buffers_free.pop();
        let hash = self.hash_algorithm();
        let suite = self.suite_provider();
        let hmac = self.hmac();

        // key = HKDF-Expand-Label(secret, "key", "", key_length)
        let mut key = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            traffic_secret,
            b"key",
            &[],
            &mut key,
            suite.key_len(),
        )
        .map_err(Error::CryptoError)?;

        // iv = HKDF-Expand-Label(secret, "iv", "", iv_length)
        let mut iv_buf = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            traffic_secret,
            b"iv",
            &[],
            &mut iv_buf,
            suite.iv_len(),
        )
        .map_err(Error::CryptoError)?;

        // sn_key = HKDF-Expand-Label(secret, "sn", "", key_length)
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            traffic_secret,
            b"sn",
            &[],
            &mut sn_key,
            suite.key_len(),
        )
        .map_err(Error::CryptoError)?;

        let cipher = suite.create_cipher(&key).map_err(Error::CryptoError)?;

        let mut iv = [0u8; 12];
        iv.copy_from_slice(&iv_buf);

        secret.extend_from_slice(traffic_secret);

        Ok(EpochKeys {
            cipher,
            iv,
            traffic_secret: secret,
            sn_key,
        })
    }

    /// Compute verify_data for Finished messages.
    ///
    /// finished_key = HKDF-Expand-Label(traffic_secret, "finished", "", Hash.len)
    /// verify_data = HMAC(finished_key, transcript_hash)
    ///
    /// We use `hkdf_extract(salt=finished_key, IKM=transcript_hash)` to compute
    /// the HMAC because HKDF-Extract is defined as HMAC-Hash(salt, IKM) (RFC 5869
    /// §2.2). This gives us a generic HMAC that works for any hash algorithm
    /// (SHA-256, SHA-384) without needing a separate per-algorithm HMAC API.
    pub fn compute_verify_data(&self, traffic_secret: &[u8]) -> Result<Buf, Error> {
        let hash = self.hash_algorithm();
        let hash_len = hash.output_len();
        let hmac = self.hmac();

        // finished_key = HKDF-Expand-Label(secret, "finished", "", Hash.len)
        let mut finished_key = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            traffic_secret,
            b"finished",
            &[],
            &mut finished_key,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        let mut transcript_hash = Buf::new();
        self.transcript_hash(&mut transcript_hash);

        // HMAC(finished_key, transcript_hash) via HKDF-Extract(salt=key, IKM=data)
        let mut verify_data = Buf::new();
        prf_hkdf::hkdf_extract(
            hmac,
            hash,
            &finished_key,
            &transcript_hash,
            &mut verify_data,
        )
        .map_err(Error::CryptoError)?;

        Ok(verify_data)
    }

    // =========================================================================
    // Transcript Management
    // =========================================================================

    pub fn transcript_hash(&self, out: &mut Buf) {
        let hash = self.hash_algorithm();
        let mut ctx = self
            .config
            .crypto_provider()
            .hash_provider
            .create_hash(hash);
        ctx.update(&self.transcript);
        ctx.clone_and_finalize(out);
    }

    /// Compute transcript hash of arbitrary data (e.g. empty for "derived" label).
    fn transcript_hash_of(&self, data: &[u8]) -> Buf {
        let hash = self.hash_algorithm();
        let mut ctx = self
            .config
            .crypto_provider()
            .hash_provider
            .create_hash(hash);
        ctx.update(data);
        let mut out = Buf::new();
        ctx.clone_and_finalize(&mut out);
        out
    }

    /// Replace transcript with message_hash for HelloRetryRequest.
    ///
    /// Per RFC 8446 Section 4.4.1: Hash replaces transcript with
    /// message_hash = 0xFE || 00 00 Hash.length || Hash(CH1)
    ///
    /// `split_at` is the byte offset that separates the portion to hash (CH1)
    /// from the tail to preserve (HRR bytes appended by next_handshake).
    /// The transcript becomes: message_hash(CH1) || transcript[split_at..].
    pub fn replace_transcript_with_message_hash(&mut self, split_at: usize) {
        let hash = self.hash_algorithm();
        let mut hash_ctx = self
            .config
            .crypto_provider()
            .hash_provider
            .create_hash(hash);
        hash_ctx.update(&self.transcript[..split_at]);
        let mut hash_value = Buf::new();
        hash_ctx.clone_and_finalize(&mut hash_value);

        // Build new transcript: message_hash || tail
        let mut new_transcript = self.buffers_free.pop();
        // message_hash construct: msg_type=0xFE, length(3)=hash_len
        new_transcript.push(0xFE);
        let hash_len = hash_value.len() as u32;
        new_transcript.extend_from_slice(&hash_len.to_be_bytes()[1..]);
        new_transcript.extend_from_slice(&hash_value);
        // Append the preserved tail (HRR bytes)
        new_transcript.extend_from_slice(&self.transcript[split_at..]);

        let old = mem::replace(&mut self.transcript, new_transcript);
        self.buffers_free.push(old);
    }

    // =========================================================================
    // Peer Encryption Management
    // =========================================================================

    pub fn enable_peer_encryption(&mut self) -> Result<(), InternalError> {
        debug!("Peer encryption enabled");
        self.peer_encryption_enabled = true;

        // Re-parse any buffered epoch 2+ records
        let maybe_index = self
            .queue_rx
            .iter()
            .position(|i| i.records().iter().any(|r| r.record().sequence.epoch >= 2));

        let Some(index) = maybe_index else {
            return Ok(());
        };

        let all = self.queue_rx.split_off(index);

        for incoming in all {
            let unhandled = incoming.into_records().filter(|r| !r.is_handled());
            let mut failures = 0;
            let cs = self.cipher_suite;

            for record in unhandled {
                let buf = record.into_buffer();
                let parsed = Incoming::parse_with_failures(&buf, self, cs, &mut failures);
                self.buffers_free.push(buf);
                if let Some(incoming) = parsed? {
                    self.insert_incoming(incoming)?;
                }
            }
        }

        Ok(())
    }

    // =========================================================================
    // Key Exchange Helpers
    // =========================================================================

    pub fn find_kx_group(
        &self,
        group: crate::types::NamedGroup,
    ) -> Option<&'static dyn SupportedKxGroup> {
        self.config.kx_groups().find(|g| g.name() == group)
    }

    // =========================================================================
    // Signature Verification
    // =========================================================================

    pub fn verify_signature(
        &self,
        cert_der: &[u8],
        data: &[u8],
        signature: &[u8],
        hash_alg: HashAlgorithm,
        sig_alg: crate::types::SignatureAlgorithm,
    ) -> Result<(), Error> {
        self.config
            .crypto_provider()
            .signature_verification
            .verify_signature(cert_der, data, signature, hash_alg, sig_alg)
            .map_err(Error::CryptoError)
    }

    // =========================================================================
    // Extract SRTP Keying Material
    // =========================================================================

    pub fn extract_srtp_keying_material(
        &self,
        profile: crate::crypto::SrtpProfile,
    ) -> Result<(ArrayVec<u8, 88>, crate::crypto::SrtpProfile), Error> {
        let hash = self.hash_algorithm();
        let hash_len = hash.output_len();
        let hmac = self.hmac();

        let exp_master = self
            .exporter_master_secret
            .as_ref()
            .ok_or(Error::CryptoError(
                CryptoError::ExporterMasterSecretNotDerived,
            ))?;

        let total_len = profile.keying_material_len();

        // RFC 8446 Section 7.5:
        // 1. derived_secret = Derive-Secret(exporter_master_secret, label, "")
        let empty_hash = self.transcript_hash_of(b"");
        let mut derived = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            exp_master,
            b"EXTRACTOR-dtls_srtp",
            &empty_hash,
            &mut derived,
            hash_len,
        )
        .map_err(Error::CryptoError)?;

        // 2. result = HKDF-Expand-Label(derived_secret, "exporter", Hash(context), length)
        let context_hash = self.transcript_hash_of(b"");
        let mut keying_material_buf = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            &derived,
            b"exporter",
            &context_hash,
            &mut keying_material_buf,
            total_len,
        )
        .map_err(Error::CryptoError)?;

        let mut keying_material = ArrayVec::new();
        for &b in keying_material_buf.iter().take(total_len) {
            keying_material.push(b);
        }

        Ok((keying_material, profile))
    }

    pub fn random(&mut self) -> Result<Random, CryptoError> {
        Random::new(&mut self.rng)
    }

    pub fn random_arr<const N: usize>(&mut self) -> Result<[u8; N], CryptoError> {
        self.rng.random()
    }

    pub fn seeded_random_arr<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.rng.seeded_bytes()
    }
}

impl Entry {
    fn fragment(&self) -> &[u8] {
        &self.fragment[..self.fragment_len]
    }

    fn was_sent_as(&self, seq: u64) -> bool {
        self.send_seq == seq
            || self.fragment[self.fragment_len..]
                .as_chunks::<8>()
                .0
                .iter()
                .any(|previous| *previous == seq.to_be_bytes())
    }
}

// =========================================================================
// Helper Functions
// =========================================================================

/// Pick a random AEAD encryption threshold in `[3/4 * limit, limit]`.
///
/// Jittering prevents both sides from triggering KeyUpdate simultaneously
/// when they share the same configured limit.
fn jittered_aead_threshold(limit: u64, rng: &mut SeededRng) -> u64 {
    let quarter = limit / 4;
    if quarter == 0 {
        return limit;
    }
    let offset: u64 = rng.jitter_u64() % (quarter + 1);
    limit - quarter + offset
}

/// Fragments of one message. Holds one more than assembly accepts, so that
/// assembly reports the excess.
type MessageFragments<'a> = ArrayVec<(&'a Handshake, &'a [u8]), { MAX_DEFRAGMENT_HANDSHAKES + 1 }>;

fn unhandled_handshakes(queue: &QueueRx) -> impl Iterator<Item = (&Handshake, &[u8])> {
    queue
        .iter()
        .flat_map(|incoming| incoming.records().iter())
        .flat_map(|record| record.handshakes().iter().map(|h| (h, record.buffer())))
        .filter(|(h, _)| !h.is_handled())
}

/// Collect the queued fragments that cover message `seq` from its start up to
/// the first gap, in offset order.
///
/// The queue is only sorted by the first fragment of each datagram. A selective
/// retransmission can group fragments differently from the original flight, so
/// neither offsets nor messages need to be contiguous in queue order.
fn message_prefix(queue: &QueueRx, seq: u16) -> MessageFragments<'_> {
    let mut prefix = MessageFragments::new();
    loop {
        let end = prefix.last().map(|(h, _)| fragment_end(h));
        let mut next: Option<(&Handshake, &[u8])> = None;
        for (h, buffer) in unhandled_handshakes(queue) {
            if h.header.message_seq == seq
                && h.header.fragment_offset <= end.unwrap_or(0)
                && end.is_none_or(|end| fragment_end(h) > end)
                && next.is_none_or(|(best, _)| fragment_end(h) > fragment_end(best))
            {
                next = Some((h, buffer));
            }
        }
        let Some(next) = next else {
            return prefix;
        };
        prefix.push(next);
        if is_complete_message(&prefix) {
            return prefix;
        }
    }
}

fn is_complete_message(prefix: &MessageFragments<'_>) -> bool {
    let (Some((first, _)), Some((last, _))) = (prefix.first(), prefix.last()) else {
        return false;
    };
    fragment_end(last) == first.header.length || prefix.is_full()
}

fn fragment_end(handshake: &Handshake) -> u32 {
    handshake.header.fragment_offset + handshake.header.fragment_length
}

/// Mark every copy of a consumed message, including fragments its assembly did
/// not need, so that they do not occupy the receive queue.
fn discard_message(queue: &QueueRx, seq: u16) {
    for (h, _) in unhandled_handshakes(queue) {
        if h.header.message_seq == seq {
            h.set_handled();
        }
    }
}

/// Determine the epoch for a handshake message type.
///
/// In DTLS 1.3, ClientHello and ServerHello are sent as plaintext (epoch 0).
/// All other handshake messages are encrypted (epoch 2).
fn epoch_for_message(msg_type: MessageType) -> u16 {
    match msg_type {
        MessageType::ClientHello | MessageType::ServerHello => 0,
        _ => 2,
    }
}

/// Reconstruct a full sequence number from a partial value (RFC 9147 Section 4.2.2).
///
/// Uses a sliding window centered on the expected sequence to find the full
/// 48-bit sequence that is closest to `expected`.
fn reconstruct_sequence(partial: u64, expected: u64, bits: u32) -> u64 {
    let mask = (1u64 << bits) - 1;
    let window = 1u64 << bits;
    let half = window / 2;

    let received_partial = partial & mask;
    let expected_partial = expected & mask;

    let diff = (received_partial as i64) - (expected_partial as i64);
    let diff = if diff > half as i64 {
        diff - window as i64
    } else if diff < -(half as i64) {
        diff + window as i64
    } else {
        diff
    };

    // Clamp to 0 to avoid underflow for very early sequence numbers
    (expected as i64 + diff).max(0) as u64
}

// =========================================================================
// RecordHandler Implementation
// =========================================================================

impl RecordHandler for Engine {
    fn pop_buffer(&mut self) -> Buf {
        Engine::pop_buffer(self)
    }

    fn push_buffer(&mut self, buffer: Buf) {
        Engine::push_buffer(self, buffer);
    }

    fn classify_record(&mut self, mut record: Record) -> Result<Option<Record>, Error> {
        if let Some(cn_seq) = self.close_notify_sequence
            && record.record().sequence > cn_seq
        {
            self.push_buffer(record.into_buffer());
            return Ok(None);
        }

        let epoch = record.record().sequence.epoch;
        if epoch == 0
            && self.peer_encryption_enabled
            && record.record().content_type == ContentType::Handshake
        {
            // Preserve duplicate-flight responses while discarding only the
            // plaintext record, including when protected records follow it.
            // After the handshake a plaintext ClientHello or Finished is stale
            // or forged. It must not trigger a resend.
            let dupe_seq = record
                .first_handshake()
                .and_then(|handshake| handshake.dupe_triggers_resend());
            self.push_buffer(record.into_buffer());
            let can_resend = dupe_seq.is_some_and(|seq| seq < self.peer_handshake_seq_no)
                && !self.release_app_data
                && !self.flight_saved_records.is_empty()
                && !self.flight_saved_records.iter().any(|entry| entry.acked);
            if can_resend && self.timers.request_resend(&mut self.rng) {
                self.flight_resend("dupe triggers resend")?;
            }
            return Ok(None);
        }

        if epoch == 0
            && self.peer_encryption_enabled
            && matches!(
                record.record().content_type,
                ContentType::Ack | ContentType::Alert
            )
        {
            // Plaintext ACKs and alerts after peer encryption is enabled are
            // unauthenticated and must not be acted on. Mirrors DTLS 1.2.
            self.push_buffer(record.into_buffer());
            return Ok(None);
        }

        match record.record().content_type {
            ContentType::Handshake if self.release_app_data && self.is_client && epoch >= 3 => {
                let count = record.handshakes().len();
                record.retain_handshakes(|handshake| {
                    handshake.header.msg_type != MessageType::NewSessionTicket
                        || handshake.header.message_seq >= self.peer_handshake_seq_no
                });
                // An ACK covers the whole record. If fresh messages remain,
                // wait for normal post-handshake processing to ACK them.
                if count > 0 && record.handshakes().is_empty() {
                    let seq = record.record().sequence;
                    let _ = self
                        .received_record_numbers
                        .try_push((seq.epoch as u64, seq.sequence_number));
                    let ack = self.send_ack();
                    self.push_buffer(record.into_buffer());
                    ack?;
                    return Ok(None);
                }
                Ok(Some(record))
            }
            ContentType::Ack => {
                let fragment = record.record().fragment(record.buffer());
                self.process_ack(fragment)?;
                self.push_buffer(record.into_buffer());
                Ok(None)
            }
            ContentType::Alert => {
                // RFC 8446 §6: TLS 1.3 ignores the AlertLevel byte; severity is
                // implicit in the description (only close_notify and user_canceled
                // are non-fatal).
                let description = {
                    let fragment = record.record().fragment(record.buffer());
                    fragment.get(1).copied()
                };
                let sequence = record.record().sequence;
                self.push_buffer(record.into_buffer());

                match description {
                    Some(0) => {
                        self.receive_close_notify(sequence);
                        Ok(None)
                    }
                    Some(90) => Ok(None),
                    Some(description) => {
                        Err(Error::SecurityError(crate::SecurityError::FatalAlert {
                            description,
                        }))
                    }
                    None => Ok(None),
                }
            }
            ContentType::ChangeCipherSpec => {
                trace!("Discarding CCS record");
                self.push_buffer(record.into_buffer());
                Ok(None)
            }
            _ => Ok(Some(record)),
        }
    }

    fn is_peer_encryption_enabled(&self) -> bool {
        self.peer_encryption_enabled
    }

    fn resolve_epoch(&self, epoch_bits: u8) -> u16 {
        // Map 2-bit epoch field to full epoch.
        // In practice during handshake, epoch_bits=2 maps to epoch 2.
        // After KeyUpdate, epoch_bits cycles: 3→0→1→2→3→...
        let epoch_bits = epoch_bits as u16;

        // Check application recv epochs - return the newest (last) match
        // when multiple epochs share the same 2-bit value (e.g. epoch 3 and 7).
        let mut best = None;
        for entry in &self.app_recv_keys {
            if (entry.epoch & 0x03) == epoch_bits {
                best = Some(entry.epoch);
            }
        }

        if self.hs_recv_keys.is_some() && (2 & 0x03) == epoch_bits && !self.release_app_data {
            return 2;
        }

        if let Some(epoch) = best {
            return epoch;
        }

        if self.hs_recv_keys.is_some() && (2 & 0x03) == epoch_bits {
            return 2;
        }

        // Default to the epoch bits value
        epoch_bits
    }

    fn resolve_sequence(&self, epoch: u16, seq_bits: u64, s_flag: bool) -> u64 {
        let expected = if epoch == 2 {
            self.hs_expected_recv_seq
        } else {
            self.app_recv_keys
                .iter()
                .find(|e| e.epoch == epoch)
                .map(|e| e.expected_recv_seq)
                .unwrap_or(0)
        };

        let bits: u32 = if s_flag { 16 } else { 8 };
        reconstruct_sequence(seq_bits, expected, bits)
    }

    fn replay_check(&self, seq: Sequence) -> bool {
        // Route to the correct per-epoch replay window
        if seq.epoch == 2 {
            self.hs_replay.check(seq.sequence_number)
        } else {
            match self.app_recv_keys.iter().find(|e| e.epoch == seq.epoch) {
                Some(entry) => entry.replay.check(seq.sequence_number),
                None => false, // no keys for this epoch
            }
        }
    }

    fn replay_update(&mut self, seq: Sequence) {
        // Update the replay window for this epoch
        if seq.epoch == 2 {
            self.hs_replay.update(seq.sequence_number);
        } else if let Some(entry) = self.app_recv_keys.iter_mut().find(|e| e.epoch == seq.epoch) {
            entry.replay.update(seq.sequence_number);
        }

        // Advance expected receive sequence for this epoch
        let next = seq.sequence_number + 1;
        if seq.epoch == 2 {
            if next > self.hs_expected_recv_seq {
                self.hs_expected_recv_seq = next;
            }
        } else {
            for entry in &mut self.app_recv_keys {
                if entry.epoch == seq.epoch {
                    if next > entry.expected_recv_seq {
                        entry.expected_recv_seq = next;
                    }
                    break;
                }
            }
        }
    }

    fn min_protected_fragment_len(&self) -> usize {
        self.suite_provider().min_protected_fragment_len()
    }

    fn decrypt_record(
        &mut self,
        header: &[u8],
        seq: Sequence,
        ciphertext: &mut TmpBuf,
    ) -> Result<(), Error> {
        // Find the right keys based on epoch
        let keys = if seq.epoch == 2 {
            self.hs_recv_keys.as_mut()
        } else {
            // Look up in app recv keys
            self.app_recv_keys
                .iter_mut()
                .find(|e| e.epoch == seq.epoch)
                .map(|e| &mut e.keys)
        };

        let Some(keys) = keys else {
            return Err(Error::CryptoError(CryptoError::RecvKeysNotAvailable {
                epoch: seq.epoch,
            }));
        };

        // Construct nonce: iv XOR padded_seq
        let nonce = Nonce::xor(&keys.iv, seq.sequence_number);

        // AAD is the raw header bytes
        let aad = Aad::new_dtls13(header);

        keys.cipher
            .decrypt(ciphertext, aad, nonce)
            .map_err(Error::CryptoError)?;

        Ok(())
    }

    fn decrypt_sequence_number(
        &self,
        epoch: u16,
        seq_bytes: &mut [u8],
        ciphertext_sample: &[u8; 16],
    ) {
        // Find the sn_key for this epoch
        let sn_key = if epoch == 2 {
            self.hs_recv_keys.as_ref().map(|k| &k.sn_key)
        } else {
            self.app_recv_keys
                .iter()
                .find(|e| e.epoch == epoch)
                .map(|e| &e.keys.sn_key)
        };

        let Some(sn_key) = sn_key else {
            return; // No keys yet, leave seq bytes as-is
        };

        let mask = self.suite_provider().encrypt_sn(sn_key, ciphertext_sample);
        for (i, byte) in seq_bytes.iter_mut().enumerate() {
            *byte ^= mask[i];
        }
    }
}

#[cfg(all(
    test,
    feature = "rcgen",
    any(feature = "aws-lc-rs", feature = "rust-crypto")
))]
mod tests {
    use super::*;

    use crate::certificate::generate_self_signed_certificate;

    fn test_engine() -> Engine {
        let cert = generate_self_signed_certificate().expect("gen cert");
        let config = Arc::new(Config::builder().build().expect("build config"));
        Engine::new(config, cert)
    }

    #[test]
    fn fragment_too_far_ahead_is_not_queued() {
        let mut engine = test_engine();
        engine.peer_handshake_seq_no = 2;
        let furthest = 2 + MAX_HANDSHAKE_SEQ_AHEAD;

        engine
            .parse_packet(&plaintext_handshake(furthest + 1))
            .expect("discard fragment no flight reaches");
        assert!(engine.queue_rx.is_empty());

        engine
            .parse_packet(&plaintext_handshake(furthest))
            .expect("queue last fragment a flight reaches");
        assert_eq!(engine.queue_rx.len(), 1);
    }

    /// An empty plaintext Certificate fragment at epoch 0.
    fn plaintext_handshake(seq: u16) -> Vec<u8> {
        let mut packet = vec![22, 0xFE, 0xFD, 0, 0, 0, 0, 0, 0, 0, 1, 0, 12, 11, 0, 0, 0];
        packet.extend_from_slice(&seq.to_be_bytes());
        packet.extend_from_slice(&[0; 6]);
        packet
    }

    #[test]
    fn full_queue_keeps_fragments_needed_first() {
        let config = Config::builder()
            .max_queue_rx(2)
            .build()
            .expect("valid config");
        let cert = generate_self_signed_certificate().expect("gen cert");
        let mut engine = Engine::new(Arc::new(config), cert);
        engine.peer_handshake_seq_no = 2;
        for seq in [4, 5] {
            engine
                .parse_packet(&plaintext_handshake(seq))
                .expect("fill the queue");
        }

        // Later than everything queued, so there is nothing to give up for it.
        engine
            .parse_packet(&plaintext_handshake(6))
            .expect("drop fragment that does not fit");
        // Needed before the last entry, which makes way.
        engine
            .parse_packet(&plaintext_handshake(3))
            .expect("queue fragment needed sooner");

        let queued: Vec<u16> = engine
            .queue_rx
            .iter()
            .filter_map(|incoming| incoming.first().first_handshake())
            .map(|handshake| handshake.header.message_seq)
            .collect();
        assert_eq!(queued, [3, 4]);
    }

    #[test]
    fn full_queue_keeps_its_entries_once_peer_keys_are_installed() {
        let config = Config::builder()
            .max_queue_rx(1)
            .build()
            .expect("valid config");
        let cert = generate_self_signed_certificate().expect("gen cert");
        let mut engine = Engine::new(Arc::new(config), cert);
        engine
            .parse_packet(&plaintext_handshake(1))
            .expect("fill the queue");
        engine.peer_encryption_enabled = true;

        assert!(!engine.make_room(true));
        assert_eq!(engine.queue_rx.len(), 1);
    }

    #[test]
    fn timing_resend_queue_failure_is_fatal() {
        let now = Instant::now();
        let certificate = generate_self_signed_certificate().expect("certificate");
        let config = Arc::new(
            Config::builder()
                .dangerously_set_rng_seed(42)
                .build()
                .expect("valid config"),
        );
        let mut engine = Engine::new(config, certificate);
        engine.flight_begin(1);
        engine
            .create_plaintext_record(ContentType::Handshake, true, |fragment| fragment.push(1))
            .expect("queue original flight");
        let mut buffer = [0; 64];
        assert!(matches!(
            engine.poll_output(&mut buffer, now),
            Output::Packet(_)
        ));
        let Output::Timeout(retry_at) = engine.poll_output(&mut buffer, now) else {
            panic!("expected flight timer");
        };
        engine.config = Arc::new(
            Config::builder()
                .max_queue_tx(0)
                .build()
                .expect("inject exhausted transmit capacity"),
        );
        assert_eq!(
            engine.handle_timeout(retry_at),
            Err(Error::TransmitQueueFull)
        );
    }

    #[derive(Default)]
    struct PassthroughRecordHandler {
        buffers: BufferPool,
    }

    impl RecordHandler for PassthroughRecordHandler {
        fn pop_buffer(&mut self) -> Buf {
            self.buffers.pop()
        }

        fn push_buffer(&mut self, buffer: Buf) {
            self.buffers.push(buffer);
        }

        fn classify_record(&mut self, record: Record) -> Result<Option<Record>, Error> {
            Ok(Some(record))
        }

        fn is_peer_encryption_enabled(&self) -> bool {
            true
        }

        fn resolve_epoch(&self, _epoch_bits: u8) -> u16 {
            2
        }

        fn resolve_sequence(&self, _epoch: u16, seq_bits: u64, _s_flag: bool) -> u64 {
            seq_bits
        }

        fn replay_check(&self, _seq: Sequence) -> bool {
            true
        }

        fn replay_update(&mut self, _seq: Sequence) {}

        fn min_protected_fragment_len(&self) -> usize {
            0
        }

        fn decrypt_record(
            &mut self,
            _header: &[u8],
            _seq: Sequence,
            _ciphertext: &mut TmpBuf,
        ) -> Result<(), Error> {
            Ok(())
        }

        fn decrypt_sequence_number(
            &self,
            _epoch: u16,
            _seq_bytes: &mut [u8],
            _ciphertext_sample: &[u8; 16],
        ) {
        }
    }

    fn encrypted_key_update_record(seq: u16, message_seq: u16) -> Vec<u8> {
        let mut fragment = Vec::new();
        fragment.push(MessageType::KeyUpdate.as_u8());
        fragment.extend_from_slice(&1u32.to_be_bytes()[1..]);
        fragment.extend_from_slice(&message_seq.to_be_bytes());
        fragment.extend_from_slice(&0u32.to_be_bytes()[1..]);
        fragment.extend_from_slice(&1u32.to_be_bytes()[1..]);
        fragment.push(KeyUpdateRequest::UpdateRequested.as_u8());
        fragment.push(ContentType::Handshake.as_u8());

        let mut packet = Vec::new();
        packet.push(
            0b0010_0000
                | 0b0000_1000 // 2-byte sequence number.
                | 0b0000_0100 // explicit length.
                | 0b0000_0010, // epoch bits resolved by PassthroughRecordHandler.
        );
        packet.extend_from_slice(&seq.to_be_bytes());
        packet.extend_from_slice(&(fragment.len() as u16).to_be_bytes());
        packet.extend_from_slice(&fragment);
        packet
    }

    fn encrypted_application_data_record(seq: u16, data: &[u8]) -> Vec<u8> {
        let mut fragment = Vec::new();
        fragment.extend_from_slice(data);
        fragment.push(ContentType::ApplicationData.as_u8());

        let mut packet = Vec::new();
        packet.push(
            0b0010_0000
                | 0b0000_1000 // 2-byte sequence number.
                | 0b0000_0100 // explicit length.
                | 0b0000_0010, // epoch bits resolved by PassthroughRecordHandler.
        );
        packet.extend_from_slice(&seq.to_be_bytes());
        packet.extend_from_slice(&(fragment.len() as u16).to_be_bytes());
        packet.extend_from_slice(&fragment);
        packet
    }

    #[test]
    fn premature_datagram_recycles_its_pooled_buffer() {
        let mut engine = test_engine();
        let packet = encrypted_application_data_record(1, b"buffered ciphertext");
        engine
            .parse_packet(&packet)
            .expect("discard premature datagram");
        let mut output = [0u8; 2048];
        assert!(matches!(
            engine.poll_output(&mut output, Instant::now()),
            Output::Timeout(_)
        ));

        let mut buffer = engine.pop_buffer();
        buffer.resize(2048, 0xAA);
        engine.push_buffer(buffer);

        engine
            .parse_packet(&packet)
            .expect("discard duplicate datagram");
        assert!(matches!(
            engine.poll_output(&mut output, Instant::now()),
            Output::Timeout(_)
        ));
        assert!(engine.queue_rx.is_empty());
        assert!(
            engine.pop_buffer().into_vec().capacity() >= 2048,
            "discarding a duplicate must preserve its reusable receive allocation"
        );
    }

    #[test]
    fn handshake_ack_with_pending_gap_schedules_next_ack_in_the_future() {
        let now = Instant::now();
        let mut engine = test_engine();
        engine.set_cipher_suite(Dtls13CipherSuite::AES_128_GCM_SHA256);
        let mut secret = Buf::new();
        secret.extend_from_slice(&[0x42; 32]);
        engine
            .install_handshake_keys(&secret, &secret)
            .expect("install handshake keys");

        // Seed the receive queue directly to exercise the scheduler independently of packet I/O.
        engine.peer_handshake_seq_no = 1;
        engine.queue_rx.push_back(parsed_key_update(0));
        engine.received_record_numbers.push((2, 0));
        assert!(engine.has_gap_in_incoming_handshake());
        engine.maybe_schedule_handshake_ack(now);
        assert_eq!(engine.poll_timeout(now), now);

        engine
            .maybe_flush_handshake_ack(now)
            .expect("flush handshake ACK");

        assert_eq!(
            engine.poll_timeout(now),
            deadline(now, engine.timers.rto() / 4)
        );
        assert!(engine.poll_timeout(now) > now);
    }

    #[test]
    fn new_gap_promotes_delayed_prefix_ack_but_not_a_paced_ack() {
        let now = Instant::now();
        for server in [false, true] {
            let mut engine = protected_test_engine();
            engine.set_client(!server);
            engine.release_app_data = false;
            if !server {
                engine.app_send_keys = None;
            }
            engine.peer_handshake_seq_no = 1;
            engine.received_record_numbers.push((2, 0));
            assert!(engine_packets(&mut engine, now).is_empty());
            let delayed = engine.poll_timeout(now);
            assert_eq!(delayed, now + engine.timers.rto() / 4);

            let gap_at = now + engine.timers.rto() / 8;
            engine
                .insert_incoming(parsed_key_update_with_seq(2, 2))
                .expect("queue later message");
            assert!(engine_packets(&mut engine, gap_at).is_empty());
            assert_eq!(
                engine.poll_timeout(gap_at),
                gap_at,
                "new gap needs an immediate ACK"
            );

            engine.handle_timeout(gap_at).expect("ACK gap");
            assert_eq!(engine_packets(&mut engine, gap_at).len(), 1);
            let paced = gap_at + engine.timers.rto() / 4;
            assert_eq!(engine.poll_timeout(gap_at), paced);
            engine.handle_timeout(delayed).expect("old deadline");
            assert!(engine_packets(&mut engine, delayed).is_empty());
            assert_eq!(engine.poll_timeout(delayed), paced);
        }
    }

    #[test]
    fn regrouped_fragments_assemble_regardless_of_queue_order() {
        const VERIFY: (MessageType, u16, &[u8]) = (
            MessageType::CertificateVerify,
            0,
            &[4, 3, 0, 8, 1, 2, 3, 4, 5, 6, 7, 8],
        );
        const FINISHED: (MessageType, u16, &[u8]) = (MessageType::Finished, 1, &[9; 32]);
        // Each datagram lists its fragments as (message, start, end). The queue only
        // sorts datagrams by their first fragment.
        let groupings = [
            // The next message sits between two fragments of the first one.
            vec![
                vec![(VERIFY, 0, 4), (FINISHED, 0, 16)],
                vec![(VERIFY, 4, 12), (FINISHED, 16, 32)],
            ],
            // A later fragment is queued ahead of the one that precedes it.
            vec![
                vec![(VERIFY, 0, 4), (VERIFY, 8, 12)],
                vec![(VERIFY, 4, 8), (FINISHED, 0, 32)],
            ],
            // An overlapping copy is not needed, but must still leave the queue.
            vec![
                vec![(VERIFY, 0, 4), (FINISHED, 0, 32)],
                vec![(VERIFY, 2, 6)],
                vec![(VERIFY, 4, 12)],
            ],
        ];
        for datagrams in groupings {
            let mut engine = test_engine();
            engine.set_cipher_suite(Dtls13CipherSuite::AES_128_GCM_SHA256);
            let mut record_seq = 0u64;
            for fragments in datagrams {
                let mut packet = Vec::new();
                for ((kind, message_seq, body), start, end) in fragments {
                    packet.push(ContentType::Handshake.as_u8());
                    packet.extend_from_slice(&[0xfe, 0xfd, 0, 0]);
                    packet.extend_from_slice(&record_seq.to_be_bytes()[2..]);
                    packet.extend_from_slice(&((12 + end - start) as u16).to_be_bytes());
                    packet.push(kind.as_u8());
                    packet.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
                    packet.extend_from_slice(&message_seq.to_be_bytes());
                    packet.extend_from_slice(&(start as u32).to_be_bytes()[1..]);
                    packet.extend_from_slice(&((end - start) as u32).to_be_bytes()[1..]);
                    packet.extend_from_slice(&body[start..end]);
                    record_seq += 1;
                }
                engine.parse_packet(&packet).expect("queue datagram");
            }

            let mut buffer = Buf::new();
            for (kind, _, body) in [VERIFY, FINISHED] {
                assert!(!engine.has_gap_in_incoming_handshake());
                assert!(engine.has_complete_handshake(kind));
                engine
                    .next_handshake(kind, &mut buffer)
                    .expect("assemble message")
                    .expect("message is complete");
                assert_eq!(&buffer[..], body);
                engine.advance_peer_handshake_seq();
            }
            engine.purge_handled_queue_rx();
            assert!(engine.queue_rx.is_empty(), "consumed fragments remain");
        }
    }

    #[test]
    fn later_message_exposes_missing_tail_of_fragmented_handshake() {
        let now = Instant::now();
        let mut sender = protected_test_engine();
        sender.config = Arc::new(Config::builder().mtu(64).build().expect("minimum MTU"));
        for (kind, length) in [(MessageType::Certificate, 60), (MessageType::Finished, 32)] {
            sender
                .create_handshake(kind, |body, _| {
                    body.resize(length, 0);
                    Ok(())
                })
                .expect("fragmented message");
        }
        let packets = engine_packets(&mut sender, now);
        assert_eq!(packets.len(), 4);
        let mut receiver = protected_test_engine();
        receiver.release_app_data = false;
        let mut secret = Buf::new();
        secret.extend_from_slice(&[0x42; 32]);
        receiver
            .install_handshake_keys(&secret, &secret)
            .expect("receive handshake keys");
        receiver.parse_packet(&packets[0]).expect("first fragment");
        assert!(engine_packets(&mut receiver, now).is_empty());
        assert!(receiver.poll_timeout(now) > now);
        receiver
            .parse_packet(&packets[2])
            .expect("next message without certificate tail");
        assert!(engine_packets(&mut receiver, now).is_empty());
        assert_eq!(receiver.poll_timeout(now), now);
    }

    #[test]
    fn split_ack_pacing_starts_when_the_last_batch_is_queued() {
        let now = Instant::now();
        let mut engine = protected_test_engine();
        engine.release_app_data = false;
        engine.config = Arc::new(
            Config::builder()
                .mtu(64)
                .max_queue_tx(1)
                .build()
                .expect("one slot"),
        );
        for n in 0..3 {
            engine.received_record_numbers.push((2, n));
        }
        assert!(engine_packets(&mut engine, now).is_empty());
        let first = engine.poll_timeout(now);
        engine.handle_timeout(first).expect("first batch");
        assert_eq!(engine_packets(&mut engine, first).len(), 1);
        assert_eq!(engine.poll_timeout(first), first);

        let late = first + engine.timers.rto() / 2;
        engine
            .handle_timeout(late)
            .expect("resume second batch late");
        assert_eq!(engine_packets(&mut engine, late).len(), 1);
        assert_eq!(engine.poll_timeout(late), late + engine.timers.rto() / 4);
    }

    #[test]
    fn plaintext_gap_does_not_arm_ack_until_a_protected_record_arrives() {
        let now = Instant::now();
        for server in [false, true] {
            let mut engine = protected_test_engine();
            engine.release_app_data = false;
            if !server {
                engine.app_send_keys = None;
            }

            // Anyone can inject this fragment before peer encryption is enabled.
            engine.peer_encryption_enabled = false;
            engine
                .parse_packet(&plaintext_handshake(4))
                .expect("queue forged fragment");
            engine.peer_encryption_enabled = true;
            assert!(engine.has_gap_in_incoming_handshake());

            assert!(engine_packets(&mut engine, now).is_empty());
            assert!(
                engine.poll_timeout(now) > now,
                "server={server}: nothing to ACK must not request an immediate wake"
            );

            engine.received_record_numbers.push((2, 0));
            assert!(engine_packets(&mut engine, now).is_empty());
            assert_eq!(engine.poll_timeout(now), now, "a gap is ACKed at once");
            engine.handle_timeout(now).expect("flush ACK");
            assert_eq!(engine_packets(&mut engine, now).len(), 1);
            assert!(engine.poll_timeout(now) > now);
        }
    }

    fn parsed_key_update(seq: u16) -> Incoming {
        parsed_key_update_with_seq(seq, 0)
    }

    fn parsed_key_update_with_seq(seq: u16, message_seq: u16) -> Incoming {
        Incoming::parse_packet(
            &encrypted_key_update_record(seq, message_seq),
            &mut PassthroughRecordHandler::default(),
            Some(Dtls13CipherSuite::AES_128_GCM_SHA256),
        )
        .expect("parse key update packet")
        .expect("packet contains a record")
    }

    fn parsed_key_update_with_app_data(key_update_seq: u16, app_seq: u16) -> Incoming {
        let mut packet = encrypted_key_update_record(key_update_seq, 0);
        packet.extend_from_slice(&encrypted_application_data_record(app_seq, b"app-data"));
        Incoming::parse_packet(
            &packet,
            &mut PassthroughRecordHandler::default(),
            Some(Dtls13CipherSuite::AES_128_GCM_SHA256),
        )
        .expect("parse coalesced packet")
        .expect("packet contains records")
    }

    /// Issue 2: Epoch-0 sequence number must have an overflow guard.
    ///
    /// Per RFC 9147 §4.2, implementations MUST NOT allow the sequence number
    /// to exceed MAX_SEQUENCE_NUMBER (2^48 - 1). This test sets the counter
    /// to MAX and verifies that `create_plaintext_record` returns an error.
    #[test]
    fn epoch_0_sequence_number_rejects_overflow() {
        let mut engine = test_engine();

        // Set epoch-0 sequence to MAX — the next increment should be rejected
        engine.sequence_epoch_0.sequence_number = MAX_SEQUENCE_NUMBER;

        let result = engine.create_plaintext_record(ContentType::Handshake, false, |buf| {
            buf.extend_from_slice(b"test")
        });
        assert!(
            result.is_err(),
            "epoch-0 must reject sequence overflow at MAX_SEQUENCE_NUMBER"
        );
    }

    /// Issue 3: `derive_handshake_secrets` must return the handshake_secret
    /// alongside the traffic secrets, eliminating the need for a separate
    /// `derive_handshake_secret` method.
    #[test]
    fn derive_handshake_secrets_returns_handshake_secret() {
        let mut engine = test_engine();
        engine.set_cipher_suite(Dtls13CipherSuite::AES_128_GCM_SHA256);

        // Simulate some transcript content (normally built during handshake)
        engine
            .transcript
            .extend_from_slice(b"dummy transcript for test");

        let shared_secret = [0x42u8; 32];

        // derive_handshake_secrets returns a 3-tuple:
        //   (client_hs_traffic, server_hs_traffic, handshake_secret)
        let (c_hs_traffic, _s_hs_traffic, handshake_secret) =
            engine.derive_handshake_secrets(&shared_secret).unwrap();

        // Verify the handshake_secret can reproduce the same c_hs_traffic
        let hash = engine.hash_algorithm();
        let hash_len = hash.output_len();
        let hmac = engine.hmac();

        let mut transcript_hash = Buf::new();
        engine.transcript_hash(&mut transcript_hash);

        let mut c_hs_manual = Buf::new();
        prf_hkdf::hkdf_expand_label_dtls13(
            hmac,
            hash,
            &handshake_secret,
            b"c hs traffic",
            &transcript_hash,
            &mut c_hs_manual,
            hash_len,
        )
        .expect("hkdf_expand_label_dtls13");

        assert_eq!(
            c_hs_manual.as_ref(),
            c_hs_traffic.as_ref(),
            "handshake_secret from derive_handshake_secrets() must reproduce \
             the same traffic secrets"
        );
    }

    /// Issue 4: `derive_early_secret` must use the buffer pool.
    ///
    /// `derive_early_secret` takes `&mut self` and allocates its output buffer
    /// via `self.buffers_free.pop()`, reusing pooled allocations instead of
    /// creating a fresh `Buf::new()`.
    #[test]
    fn derive_early_secret_uses_buffer_pool() {
        let mut engine = test_engine();
        engine.set_cipher_suite(Dtls13CipherSuite::AES_128_GCM_SHA256);

        // Pre-fill the pool with a buffer that has allocated capacity.
        // BufferPool::push clears contents but retains the allocation.
        let mut marked = engine.pop_buffer();
        marked.extend_from_slice(&[0xAA; 256]);
        engine.buffers_free.push(marked);

        // derive_early_secret takes &mut self and uses the buffer pool.
        let early_secret = engine.derive_early_secret().unwrap();

        // The returned buffer should have pooled capacity (>= 256),
        // not 0 from Buf::new().
        assert!(
            early_secret.into_vec().capacity() >= 256,
            "derive_early_secret must use the buffer pool, returning a buffer with pooled capacity"
        );
    }

    #[test]
    fn ack_tracking_full_does_not_panic_on_handshake_replacement() {
        let mut engine = test_engine();

        let first = parsed_key_update(0);
        engine
            .insert_incoming(first)
            .expect("insert initial key update");
        engine.queue_rx[0]
            .first()
            .first_handshake()
            .expect("initial key update handshake")
            .set_handled();

        engine.received_record_numbers.clear();
        for sequence in 0..engine.received_record_numbers.capacity() {
            engine.received_record_numbers.push((2, sequence as u64));
        }

        let replacement = parsed_key_update(1);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine
                .insert_incoming(replacement)
                .expect("replace handled key update")
        }));

        assert!(
            result.is_ok(),
            "full ACK bookkeeping must not panic when a handled handshake is replaced"
        );
        assert_eq!(engine.queue_rx.len(), 1);
        assert_eq!(
            engine.queue_rx[0].first().record().sequence.sequence_number,
            1
        );
        assert_eq!(
            engine.received_record_numbers.len(),
            engine.received_record_numbers.capacity(),
            "overflowing ACK bookkeeping should keep existing entries and drop the extra one"
        );
    }

    #[test]
    fn ack_tracking_ignores_non_handshake_records_in_coalesced_datagram() {
        let mut engine = test_engine();

        let incoming = parsed_key_update_with_app_data(7, 8);
        assert_eq!(incoming.records().len(), 2);
        assert_eq!(
            incoming.records()[0].record().content_type,
            ContentType::Handshake
        );
        assert_eq!(
            incoming.records()[1].record().content_type,
            ContentType::ApplicationData
        );

        engine
            .insert_incoming(incoming)
            .expect("insert coalesced datagram");

        assert_eq!(
            engine.received_record_numbers.as_slice(),
            &[(2, 7)],
            "ACK bookkeeping must include only handshake records"
        );
    }

    #[test]
    fn malformed_ack_record_number_vector_is_ignored() {
        let mut engine = test_engine();
        let fragment = engine.pop_buffer();
        engine.flight_saved_records.push(Entry {
            content_type: ContentType::Handshake,
            epoch: 2,
            send_seq: 7,
            fragment_len: fragment.len(),
            fragment,
            acked: false,
        });

        let mut malformed_ack = Vec::new();
        malformed_ack.extend_from_slice(&17u16.to_be_bytes());
        malformed_ack.extend_from_slice(&2u64.to_be_bytes());
        malformed_ack.extend_from_slice(&7u64.to_be_bytes());
        malformed_ack.push(0);

        engine.process_ack(&malformed_ack).unwrap();

        assert!(
            !engine.flight_saved_records[0].acked,
            "malformed ACK vector length must not partially acknowledge records"
        );
    }

    fn protected_test_engine() -> Engine {
        let mut engine = test_engine();
        engine.set_cipher_suite(Dtls13CipherSuite::AES_128_GCM_SHA256);
        let mut secret = Buf::new();
        secret.extend_from_slice(&[0x42; 32]);
        engine
            .install_handshake_keys(&secret, &secret)
            .expect("handshake keys");
        engine
            .install_application_keys(&secret, &secret)
            .expect("application keys");
        engine
            .enable_peer_encryption()
            .expect("enable peer encryption");
        engine.release_application_data();
        engine.flight_stop_resend_timers();
        engine
    }

    fn engine_packets(engine: &mut Engine, now: Instant) -> Vec<Vec<u8>> {
        let mut packets = Vec::new();
        let mut buffer = [0; 2048];
        loop {
            match engine.poll_output(&mut buffer, now) {
                Output::Packet(packet) => packets.push(packet.to_vec()),
                Output::Timeout(_) => return packets,
                output => panic!("unexpected output: {output:?}"),
            }
        }
    }

    fn ack_for(records: &[(u64, u64)]) -> Vec<u8> {
        let mut ack = Vec::new();
        ack.extend_from_slice(&((records.len() * 16) as u16).to_be_bytes());
        for (epoch, seq) in records {
            ack.extend_from_slice(&epoch.to_be_bytes());
            ack.extend_from_slice(&seq.to_be_bytes());
        }
        ack
    }

    #[test]
    fn partial_ack_fast_retry_is_selective_deduplicated_and_budgeted() {
        let now = Instant::now();
        let mut engine = protected_test_engine();
        engine.flight_begin(2);
        engine
            .create_plaintext_record(ContentType::Handshake, true, |fragment| fragment.push(0))
            .expect("save ServerHello");
        for n in 0..3 {
            engine
                .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| {
                    fragment.extend_from_slice(&[n; 400])
                })
                .expect("save handshake fragment");
        }
        engine_packets(&mut engine, now);
        let flight_deadline = engine.poll_timeout(now);
        let next_seq = engine.hs_send_seq;
        engine
            .process_ack(&ack_for(&[(2, 0), (2, 2)]))
            .expect("partial ACK");
        assert_eq!(engine.hs_send_seq, next_seq + 1, "resend only the hole");
        let records = &engine.flight_saved_records;
        assert!(records[0].acked, "ServerHello was implicitly received");
        assert_eq!(records[2].fragment(), &[1; 400]);
        assert_eq!(records[2].send_seq, next_seq);
        assert_eq!(engine_packets(&mut engine, now).len(), 1);
        assert!(flight_deadline > now);
        let retry_deadline = engine.poll_timeout(now);
        assert!(
            retry_deadline > flight_deadline,
            "fast retry advances backoff"
        );
        for _ in 0..100 {
            engine
                .process_ack(&ack_for(&[(2, 2), (2, 0)]))
                .expect("duplicate or reordered ACK");
            engine.handle_timeout(now).expect("same-instant clock");
            assert!(engine_packets(&mut engine, now).is_empty());
            assert_eq!(engine.poll_timeout(now), retry_deadline);
        }
        engine
            .process_ack(&ack_for(&[(2, 1)]))
            .expect("late ACK for original hole");
        assert!(engine.flight_saved_records.is_empty());
        assert!(engine.poll_timeout(now) > now + Duration::from_secs(60));
    }

    #[test]
    fn partial_acks_share_timer_budget_and_allow_one_fast_retry_per_flight() {
        let now = Instant::now();
        for (retries, expected_resends) in [(0, 0), (1, 3), (3, 1)] {
            let mut engine = protected_test_engine();
            let config = Config::builder()
                .flight_retries(retries)
                .build()
                .expect("retry config");
            engine.timers = HandshakeTimers::new(&config, &mut engine.rng);
            engine.timers.start_handshake(now);
            engine.flight_begin(2);
            for n in 0..4 {
                engine
                    .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| {
                        fragment.push(n)
                    })
                    .expect("save flight");
            }
            engine_packets(&mut engine, now);
            engine
                .process_ack(&ack_for(&[(2, 1)]))
                .expect("partial ACK");
            assert_eq!(engine.hs_send_seq, 4 + expected_resends);
            engine_packets(&mut engine, now);
            let next_seq = engine.hs_send_seq;
            engine
                .process_ack(&ack_for(&[(2, 3)]))
                .expect("new ACK progress");
            assert_eq!(engine.hs_send_seq, next_seq, "one fast retry per flight");
            assert!(engine_packets(&mut engine, now).is_empty());
            for _ in 1..retries {
                let at = engine.poll_timeout(now);
                engine.handle_timeout(at).expect("remaining timer retry");
                assert!(!engine_packets(&mut engine, at).is_empty());
            }
            let at = engine.poll_timeout(now);
            assert_eq!(
                engine.handle_timeout(at),
                Err(Error::Timeout(crate::TimeoutError::Handshake))
            );
            engine.flight_begin(4);
            assert!(engine.fast_retry == FastRetry::Ready);
        }
    }

    #[test]
    fn last_retry_recovers_both_a_gap_and_a_missing_suffix() {
        let now = Instant::now();
        let mut engine = protected_test_engine();
        let config = Config::builder()
            .flight_retries(1)
            .build()
            .expect("one retry");
        engine.timers = HandshakeTimers::new(&config, &mut engine.rng);
        engine.flight_begin(2);
        for n in 0..3 {
            engine
                .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| {
                    fragment.push(n)
                })
                .expect("save flight");
        }
        engine_packets(&mut engine, now);
        engine
            .process_ack(&ack_for(&[(2, 1)]))
            .expect("only middle record arrived");
        assert!(!engine_packets(&mut engine, now).is_empty());
        let retry_deadline = engine.poll_timeout(now);
        // The peer can only ACK the new transmissions of the two lost records.
        engine
            .process_ack(&ack_for(&[(2, 3), (2, 4)]))
            .expect("ACK both retries");
        assert!(engine_packets(&mut engine, now).is_empty());
        engine
            .handle_timeout(retry_deadline)
            .expect("flight recovered before retry exhaustion");
        assert!(engine_packets(&mut engine, retry_deadline).is_empty());
        assert!(engine.flight_saved_records.is_empty());
    }

    #[test]
    fn partial_ack_progress_suppresses_duplicate_flight_responses() {
        let now = Instant::now();
        for encrypted_peer in [false, true] {
            let mut engine = protected_test_engine();
            engine.release_app_data = false;
            engine.peer_encryption_enabled = encrypted_peer;
            engine.peer_handshake_seq_no = 1;
            engine.flight_begin(2);
            for _ in 0..3 {
                engine
                    .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| {
                        fragment.push(0)
                    })
                    .expect("save flight");
            }
            engine_packets(&mut engine, now);
            engine
                .process_ack(&ack_for(&[(2, 0)]))
                .expect("partial ACK");
            engine_packets(&mut engine, now);
            let next_seq = engine.hs_send_seq;
            let retry_at = engine.poll_timeout(now);
            // A stale ClientHello reaches either classify_record or insert_incoming_handshake.
            let mut duplicate = plaintext_handshake(0);
            duplicate[13] = MessageType::ClientHello.as_u8();
            for _ in 0..3 {
                engine.parse_packet(&duplicate).expect("duplicate flight");
                assert!(engine_packets(&mut engine, now).is_empty());
                assert_eq!(engine.hs_send_seq, next_seq);
                assert_eq!(engine.poll_timeout(now), retry_at);
            }
        }
    }

    #[test]
    fn abort_cancels_partial_handshake_acks_permanently() {
        let now = Instant::now();
        let mut engine = protected_test_engine();
        engine.release_app_data = false;
        engine.received_record_numbers.push((2, 0));
        assert!(engine_packets(&mut engine, now).is_empty());
        let at = engine.poll_timeout(now);
        assert_eq!(at, now + engine.timers.rto() / 4);
        engine.abort();
        assert!(engine_packets(&mut engine, now).is_empty());
        engine
            .handle_timeout(at)
            .expect("advance past cancelled ACK");
        assert!(engine_packets(&mut engine, at).is_empty());
        assert!(engine.poll_timeout(at) > at + Duration::from_secs(60));
    }

    #[test]
    fn consumed_prefix_gets_paced_acks_on_highest_epoch_for_both_roles() {
        let now = Instant::now();
        for server in [false, true] {
            for rto in [Duration::from_secs(1), Duration::from_nanos(1)] {
                let mut engine = protected_test_engine();
                let config = Config::builder()
                    .flight_start_rto(rto)
                    .build()
                    .expect("RTO");
                engine.timers = HandshakeTimers::new(&config, &mut engine.rng);
                engine.timers.stop();
                engine.release_app_data = false;
                if !server {
                    engine.app_send_keys = None;
                }
                assert!(engine.queue_rx.is_empty());
                engine.received_record_numbers.push((2, 0));
                engine.maybe_schedule_handshake_ack(now);
                let mut at = engine.poll_timeout(now);
                assert_eq!(
                    at,
                    now + (engine.timers.rto() / 4).max(Duration::from_nanos(1))
                );
                for _ in 0..2 {
                    engine.handle_timeout(at).expect("ACK consumed prefix");
                    let packets = engine_packets(&mut engine, at);
                    assert_eq!(packets.len(), 1);
                    assert_eq!(packets[0][0] & 0x03, if server { 3 } else { 2 });
                    assert!(engine.poll_timeout(at) > at);
                    engine
                        .handle_timeout(at)
                        .expect("no same-instant ACK storm");
                    assert!(engine_packets(&mut engine, at).is_empty());
                    at = engine.poll_timeout(at);
                }
            }
        }
    }

    #[test]
    fn reordered_key_update_waits_for_processing_before_ack() {
        let now = Instant::now();
        let mut sender = protected_test_engine();
        let mut server = protected_test_engine();
        server.release_app_data = false;
        sender.next_handshake_seq_no = 1;
        sender
            .create_key_update(KeyUpdateRequest::UpdateNotRequested)
            .expect("send update after Finished");
        for packet in engine_packets(&mut sender, now) {
            server
                .parse_packet(&packet)
                .expect("update arrives before Finished");
            assert!(engine_packets(&mut server, now).is_empty());
        }
        server.received_record_numbers.push((2, 0));
        server.handle_timeout(now).expect("ACK handshake gap");
        let partial = engine_packets(&mut server, now);
        assert_eq!(partial.len(), 1);
        server.advance_peer_handshake_seq();
        server.send_ack().expect("ACK Finished");
        server.release_application_data_retaining_handshake_keys();
        for packet in partial.into_iter().chain(engine_packets(&mut server, now)) {
            sender.parse_packet(&packet).expect("receive handshake ACK");
            engine_packets(&mut sender, now);
            assert!(sender.is_key_update_in_flight());
        }
        server
            .next_handshake_no_transcript(MessageType::KeyUpdate, &mut Buf::new())
            .expect("parse buffered update")
            .expect("queued KeyUpdate");
        server.update_recv_keys().expect("install receive keys");
        server.send_ack().expect("ACK processed update");
        for packet in engine_packets(&mut server, now) {
            sender.parse_packet(&packet).expect("receive update ACK");
            engine_packets(&mut sender, now);
        }
        assert_eq!(sender.app_send_epoch(), 4);
    }

    #[test]
    fn prefix_ack_waits_for_more_batches_before_retrying_suffix() {
        let now = Instant::now();
        let mut engine = protected_test_engine();
        engine.flight_begin(2);
        for n in 0..3 {
            engine
                .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| {
                    fragment.push(n)
                })
                .expect("save flight");
        }
        engine_packets(&mut engine, now);
        let original = engine.poll_timeout(now);
        engine
            .process_ack(&ack_for(&[(2, 0)]))
            .expect("first batch");
        assert!(engine_packets(&mut engine, now).is_empty());
        let retry = engine.poll_timeout(now);
        assert!(now < retry && retry < original);
        engine.handle_timeout(retry).expect("retry missing suffix");
        assert!(!engine_packets(&mut engine, retry).is_empty());
        assert_eq!(engine.hs_send_seq, 5);
    }

    #[test]
    fn ack_batches_fit_mtu_and_acknowledge_every_retained_record() {
        let now = Instant::now();
        for (mtu, count, expected_packets) in
            [(220, 13, 2), (64, 13, 7), (220, 32, 3), (64, 32, 16)]
        {
            for partial in [false, true] {
                let mut sender = protected_test_engine();
                sender.config = Arc::new(
                    Config::builder()
                        .mtu(mtu)
                        .max_queue_tx(32)
                        .build()
                        .expect("sender"),
                );
                sender.flight_begin(2);
                for n in 0..count {
                    sender
                        .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| {
                            fragment.push(n as u8)
                        })
                        .expect("save flight record");
                }
                engine_packets(&mut sender, now);
                let mut receiver = protected_test_engine();
                receiver.config = Arc::new(
                    Config::builder()
                        .mtu(mtu)
                        .max_queue_tx(3)
                        .build()
                        .expect("receiver"),
                );
                receiver.timers.stop();
                assert!(receiver.queue_rx.is_empty());
                for seq in 0..count {
                    receiver.received_record_numbers.push((2, seq as u64));
                }
                let at = if partial {
                    receiver.release_app_data = false;
                    receiver.maybe_schedule_handshake_ack(now);
                    let at = receiver.poll_timeout(now);
                    receiver.handle_timeout(at).expect("flush retained ACKs");
                    at
                } else {
                    receiver.send_ack().expect("send ACKs");
                    now
                };
                let mut packets = Vec::new();
                for _ in 0..expected_packets {
                    let batch = engine_packets(&mut receiver, at);
                    assert!((1..=3).contains(&batch.len()));
                    packets.extend(batch);
                    if receiver.poll_timeout(at) > at {
                        break;
                    }
                    receiver.handle_timeout(at).expect("resume queued ACKs");
                }
                assert!(receiver.poll_timeout(at) > at);
                assert_eq!(
                    packets.len(),
                    expected_packets,
                    "mtu={mtu}, partial={partial}"
                );
                for packet in &packets {
                    assert!(packet.len() <= mtu, "ACK datagram exceeds MTU");
                    sender.parse_packet(packet).expect("decrypt split ACK");
                    assert!(
                        engine_packets(&mut sender, at).is_empty(),
                        "in-order ACK batches must not cause retries"
                    );
                }
                assert!(sender.poll_timeout(at) > at + Duration::from_secs(60));
                assert!(
                    sender.flight_saved_records.is_empty(),
                    "ACK every retained number"
                );
                assert_eq!(
                    receiver.received_record_numbers.len(),
                    if partial { count } else { 0 }
                );
            }
        }
    }

    #[test]
    fn buffered_datagram_keeps_one_decryption_failure_budget() -> Result<(), InternalError> {
        let mut engine = test_engine();
        engine.set_cipher_suite(Dtls13CipherSuite::AES_128_GCM_SHA256);
        let mut secret = Buf::new();
        secret.extend_from_slice(&[0x42; 32]);
        engine.install_handshake_keys(&secret, &secret)?;
        engine.create_ciphertext_record(ContentType::Ack, 2, false, |fragment| {
            fragment.extend_from_slice(&[0, 0]);
        })?;
        let valid = engine_packets(&mut engine, Instant::now()).concat();
        let mut invalid = valid.clone();
        *invalid.last_mut().expect("authentication tag") ^= 1;
        let mut packet = invalid.repeat(4);
        packet.extend_from_slice(&valid);

        // Model the protected records left in one datagram after consuming ServerHello.
        let incoming =
            Incoming::parse_packet(&packet, &mut engine, None)?.expect("buffered records");
        assert_eq!(incoming.records().len(), 5);
        engine.queue_rx.push_back(incoming);
        engine.enable_peer_encryption()?;
        assert_eq!(engine.hs_expected_recv_seq, 0, "skip fifth record");

        engine.parse_packet(&valid)?;
        assert_eq!(engine.hs_expected_recv_seq, 1, "fresh datagram accepts ACK");
        Ok(())
    }

    #[test]
    fn ack_matches_mixed_transmissions_and_preserves_selective_retransmission() {
        let now = Instant::now();
        let mut engine = protected_test_engine();
        engine.flight_begin(5);
        for n in 0..3 {
            engine
                .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| {
                    fragment.push(n)
                })
                .expect("save flight record");
        }
        engine_packets(&mut engine, now);
        engine
            .flight_resend("first retransmission")
            .expect("resend flight");
        engine_packets(&mut engine, now);
        engine
            .flight_resend("second retransmission")
            .expect("resend flight");
        engine_packets(&mut engine, now);

        engine
            .process_ack(&ack_for(&[(3, 0), (2, 100)]))
            .expect("unrelated ACK");
        assert!(engine.flight_saved_records.iter().all(|entry| !entry.acked));
        // Acknowledge the first record's original send and the second's latest send.
        engine
            .process_ack(&ack_for(&[(2, 0), (2, 7)]))
            .expect("mixed ACK");
        let acked: Vec<_> = engine
            .flight_saved_records
            .iter()
            .map(|entry| entry.acked)
            .collect();
        assert_eq!(acked, [true, true, false]);
        engine_packets(&mut engine, now);
        assert!(engine.timers.poll_timeout(now) < now + Duration::from_secs(60));

        let next_seq = engine.hs_send_seq;
        engine
            .flight_resend("selective retransmission")
            .expect("resend unACKed record");
        assert_eq!(
            engine.hs_send_seq,
            next_seq + 1,
            "only the third record must be resent"
        );
        engine_packets(&mut engine, now);
        // Acknowledge the third record's intermediate transmission after another resend.
        engine
            .process_ack(&ack_for(&[(2, 5)]))
            .expect("intermediate ACK");
        assert!(engine.flight_saved_records.is_empty());
        assert!(engine.timers.poll_timeout(now) > now + Duration::from_secs(60));
    }

    #[test]
    fn duplicate_key_update_does_not_ack_discarded_new_update() {
        let now = Instant::now();
        let mut sender = protected_test_engine();
        let mut peer = protected_test_engine();
        sender
            .create_key_update(KeyUpdateRequest::UpdateNotRequested)
            .expect("send first update");
        for packet in engine_packets(&mut sender, now) {
            peer.parse_packet(&packet).expect("receive first update");
            engine_packets(&mut peer, now);
        }
        let mut buffer = Buf::new();
        assert!(
            peer.next_handshake_no_transcript(MessageType::KeyUpdate, &mut buffer)
                .expect("parse first update")
                .is_some()
        );
        peer.advance_peer_handshake_seq();
        peer.update_recv_keys().expect("rotate receive keys");
        peer.send_ack().expect("ACK first update");
        let first_ack = engine_packets(&mut peer, now);

        // A retry can already be queued when the original ACK arrives. Bundle
        // that old retry with a new update sent after the ACK permits it.
        sender.flight_resend("queued retry").expect("resend update");
        let mut coalesced = engine_packets(&mut sender, now).concat();
        for packet in first_ack {
            sender.parse_packet(&packet).expect("receive first ACK");
            engine_packets(&mut sender, now);
        }
        assert_eq!(sender.app_send_epoch(), 4);
        sender
            .create_key_update(KeyUpdateRequest::UpdateNotRequested)
            .expect("send second update");
        coalesced.extend(engine_packets(&mut sender, now).concat());

        peer.parse_packet(&coalesced)
            .expect("receive old and new updates together");
        for packet in engine_packets(&mut peer, now) {
            sender.parse_packet(&packet).expect("receive duplicate ACK");
            engine_packets(&mut sender, now);
        }
        assert!(
            sender.is_key_update_in_flight() || peer.has_complete_handshake(MessageType::KeyUpdate),
            "ACK must not retire a fresh KeyUpdate that the receiver discarded"
        );
    }

    #[test]
    fn full_queue_does_not_ack_fresh_message_beside_old_ticket() {
        assert!(acks_fresh_update_beside_old_ticket(false, 1));
        assert!(
            !acks_fresh_update_beside_old_ticket(true, 1),
            "ACK must not retire a fresh KeyUpdate that the receiver dropped"
        );
    }

    /// Whether a client ACKs a record that carries a processed ticket and a
    /// fresh KeyUpdate.
    fn acks_fresh_update_beside_old_ticket(queue_is_full: bool, update_seq: u16) -> bool {
        let now = Instant::now();
        let mut sender = protected_test_engine();
        let mut peer = protected_test_engine();
        peer.set_client(true);
        peer.peer_handshake_seq_no = 1;
        let epoch = sender.app_send_epoch();
        sender
            .create_ciphertext_record(ContentType::Handshake, epoch, false, |fragment| {
                for (msg_type, seq) in [MessageType::NewSessionTicket, MessageType::KeyUpdate]
                    .into_iter()
                    .zip([0, update_seq])
                {
                    fragment.push(msg_type.as_u8());
                    fragment.extend_from_slice(&1u32.to_be_bytes()[1..]); // length
                    fragment.extend_from_slice(&seq.to_be_bytes());
                    fragment.extend_from_slice(&0u32.to_be_bytes()[1..]); // fragment offset
                    fragment.extend_from_slice(&1u32.to_be_bytes()[1..]); // fragment length
                    fragment.push(0);
                }
            })
            .expect("old ticket and fresh update in one record");
        let packet = engine_packets(&mut sender, now).concat();

        while queue_is_full && peer.queue_rx.len() < peer.config.max_queue_rx() {
            peer.queue_rx.push_back(parsed_key_update(0));
        }
        peer.parse_packet(&packet)
            .expect("receive old ticket and fresh update");

        assert!(
            engine_packets(&mut peer, now).is_empty(),
            "must not ACK before processing the update"
        );
        let queued = peer.queue_rx.iter().any(|entry| {
            entry.first().first_handshake().is_some_and(|h| {
                h.header.msg_type == MessageType::KeyUpdate && h.header.message_seq == update_seq
            })
        });
        assert_eq!(queued, !queue_is_full);
        if peer
            .next_handshake_no_transcript(MessageType::KeyUpdate, &mut Buf::new())
            .expect("check for in-order update")
            .is_some()
        {
            peer.update_recv_keys().expect("install receive keys");
            peer.send_ack().expect("ACK update");
        }
        !engine_packets(&mut peer, now).is_empty()
    }

    #[test]
    fn reordered_update_beside_old_ticket_waits_for_missing_messages() {
        // Tickets 1 through 9 are still in transit.
        assert!(!acks_fresh_update_beside_old_ticket(false, 10));
    }

    #[test]
    fn completed_handshake_leaves_ack_capacity_for_first_key_update() {
        let now = Instant::now();
        let mut sender = protected_test_engine();
        let mut client = protected_test_engine();
        client.set_client(true);
        client.release_app_data = false;
        for n in 0..client.received_record_numbers.capacity() {
            client.received_record_numbers.push((2, n as u64));
        }
        client.release_application_data();
        sender
            .create_key_update(KeyUpdateRequest::UpdateNotRequested)
            .expect("first update");
        for packet in engine_packets(&mut sender, now) {
            client.parse_packet(&packet).expect("receive update");
            engine_packets(&mut client, now);
        }
        client
            .next_handshake_no_transcript(MessageType::KeyUpdate, &mut Buf::new())
            .expect("parse update")
            .expect("queued update");
        client.update_recv_keys().expect("install receive keys");
        client.send_ack().expect("ACK update");
        for packet in engine_packets(&mut client, now) {
            sender.parse_packet(&packet).expect("receive ACK");
            engine_packets(&mut sender, now);
        }
        assert_eq!(sender.app_send_epoch(), 4);
    }

    fn key_update_ack_after_retransmission(lost: bool) {
        let now = Instant::now();
        let mut sender = protected_test_engine();
        let mut peer = protected_test_engine();
        sender
            .create_key_update(KeyUpdateRequest::UpdateNotRequested)
            .expect("send KeyUpdate");
        sender.handle_timeout(now).expect("arm KeyUpdate timer");
        for packet in engine_packets(&mut sender, now) {
            peer.parse_packet(&packet).expect("receive KeyUpdate");
            engine_packets(&mut peer, now);
        }
        let mut buffer = Buf::new();
        assert!(
            peer.next_handshake_no_transcript(MessageType::KeyUpdate, &mut buffer)
                .expect("parse KeyUpdate")
                .is_some()
        );
        peer.advance_peer_handshake_seq();
        peer.update_recv_keys().expect("rotate peer receive keys");
        let original_numbers = peer.received_record_numbers.clone();
        peer.send_ack().expect("ACK original KeyUpdate");
        let original_ack = engine_packets(&mut peer, now);
        assert!(!original_ack.is_empty());

        sender
            .handle_timeout(now + Duration::from_secs(2))
            .expect("first KeyUpdate resend");
        assert!(!engine_packets(&mut sender, now + Duration::from_secs(2)).is_empty());
        let later = now + Duration::from_secs(7);
        sender
            .handle_timeout(later)
            .expect("second KeyUpdate resend");
        let retransmission = engine_packets(&mut sender, later);
        assert!(!retransmission.is_empty());
        let ack = if lost {
            for packet in retransmission {
                peer.parse_packet(&packet)
                    .expect("receive retransmitted KeyUpdate");
                engine_packets(&mut peer, later);
            }
            // Model a peer repeating the original ACK after the first copy was lost.
            peer.received_record_numbers = original_numbers;
            peer.send_ack().expect("repeat KeyUpdate ACK");
            let replies = engine_packets(&mut peer, later);
            assert!(!replies.is_empty(), "peer must repeat its ACK");
            replies
        } else {
            original_ack
        };
        for packet in ack {
            sender.parse_packet(&packet).expect("receive KeyUpdate ACK");
            engine_packets(&mut sender, later);
        }

        assert!(
            !sender.is_key_update_in_flight(),
            "earlier transmission must be ACKed"
        );
        assert_eq!(
            sender.app_send_epoch(),
            4,
            "ACK must rotate send keys exactly once"
        );
        assert!(sender.flight_saved_records.is_empty());
        let future = now + Duration::from_secs(120);
        sender.handle_timeout(future).expect("stay connected");
        assert!(engine_packets(&mut sender, future).is_empty());

        sender
            .create_ciphertext_record(ContentType::ApplicationData, 4, false, |fragment| {
                fragment.extend_from_slice(b"updated keys");
            })
            .expect("send on updated epoch");
        for packet in engine_packets(&mut sender, future) {
            peer.parse_packet(&packet).expect("decrypt updated epoch");
            let mut buffer = [0; 2048];
            assert!(matches!(
                peer.poll_output(&mut buffer, future),
                Output::ApplicationData(b"updated keys")
            ));
            assert!(engine_packets(&mut peer, future).is_empty());
        }
    }

    #[test]
    fn key_update_accepts_late_ack_for_original_transmission() {
        key_update_ack_after_retransmission(false);
    }

    #[test]
    fn key_update_recovers_after_lost_ack() {
        key_update_ack_after_retransmission(true);
    }

    #[test]
    fn exhausted_transmission_history_preserves_flight_and_accepts_old_ack() {
        let now = Instant::now();
        let mut engine = protected_test_engine();
        engine.flight_begin(5);
        engine
            .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| fragment.push(0))
            .expect("save flight record");
        engine_packets(&mut engine, now);
        for _ in 0..MAX_PREVIOUS_TRANSMISSIONS {
            engine
                .flight_resend("fill history")
                .expect("resend within capacity");
            engine_packets(&mut engine, now);
        }
        engine
            .create_ciphertext_record(ContentType::Handshake, 2, true, |fragment| fragment.push(1))
            .expect("save another flight record");
        engine_packets(&mut engine, now);
        // Put the record with room first: no partial resend may precede the error.
        engine.flight_saved_records.swap(0, 1);
        let next_seq = engine.hs_send_seq;
        assert_eq!(
            engine.flight_resend("history full"),
            Err(Error::TransmitHistoryFull)
        );
        assert_eq!(engine.hs_send_seq, next_seq);
        assert!(engine_packets(&mut engine, now).is_empty());
        assert_eq!(engine.flight_saved_records.len(), 2);

        engine
            .process_ack(&ack_for(&[(2, 0)]))
            .expect("ACK oldest transmission");
        assert!(engine.flight_saved_records[1].acked);
        assert_eq!(engine.hs_send_seq, next_seq + 1);
        engine_packets(&mut engine, now);
        engine
            .process_ack(&ack_for(&[(2, next_seq)]))
            .expect("ACK remaining record");
        assert!(engine.flight_saved_records.is_empty());
        assert!(engine.timers.poll_timeout(now) > now + Duration::from_secs(60));
    }

    #[test]
    fn plaintext_retransmissions_do_not_exhaust_history() {
        let now = Instant::now();
        let mut engine = protected_test_engine();
        engine
            .create_plaintext_record(ContentType::Handshake, true, |fragment| fragment.push(0))
            .expect("save plaintext record");
        engine_packets(&mut engine, now);
        for _ in 0..MAX_PREVIOUS_TRANSMISSIONS + 2 {
            engine
                .flight_resend("duplicate triggers resend")
                .expect("unbounded plaintext resend");
            engine_packets(&mut engine, now);
        }
        assert!(
            engine
                .flight_saved_records
                .iter()
                .all(|entry| entry.fragment.len() == entry.fragment_len)
        );
    }
}
