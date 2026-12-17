# MOULI governed workspace: threat model (Batch 5, item 50)

Scope: the on-device workspace (policy, four-eyes approvals, audit chain, wash) and the
Security screen built on it. Written 2026-11-26 from the code as committed on `batch2-persistence`.
Not covered: the OS image, the network stack, hosted models, the TLS client's side channels.

## What is protected
1. The audit history (who asked for what, and what the policy decided).
2. Risky actions: held until a second person approves.
3. Data sent to a model: washed first.
4. The person's own conversation, files and exports on the data disk.

## Who we defend against
| Actor | Can do | Defended by |
|---|---|---|
| A signed-in person pushing past their role | Send requests | Policy refuses; 5 refusals in a row lock them out (`/unlock` by an approver, never self); 4 refusals in 20 records raise a burst finding |
| The agent / model acting for a person | Propose tool calls | Same policy; risky calls need a second person; output washed |
| One person approving their own request | Click approve | Four-eyes: requester cannot decide |
| Someone editing `audit.log` | Change a field | Hash chain: first bad record is reported (Critical finding) |
| Someone cutting, swapping or re-chaining `audit.log` | Replace the file | Keyed checkpoint (HMAC-SHA-256): count + last hash; mismatch is written into the chain as `checkpoint.failed` |
| A locked-out person using host actions | Screenshot, ack, export | These are not policy requests; they do not clear the lockout |
| Secrets in text going to a model | Typed or pasted | Wash rules (keywords, Authorization/Bearer, URL passwords, PEM, JWT, vendor token formats) |

## Not defended (known limits)
- **Checkpoint key sits beside the log** (`state/checkpoint.key`, mode 0600). Anyone who can write
  the state folder and read that key can forge a checkpoint. It is a MAC, not a public-key
  signature: `mouli-crypto` has no Ed25519/ECDSA. Fix: key held off the device (TPM, another
  machine) or an asymmetric signature.
- **Cutting only the last record** is not flagged when the start-up session record that replaces it
  is byte-identical (same hash).
- **No wall-clock time in audit records** (logical tick only). "Odd hours" anomalies are
  impossible. Fix needs a timestamp field, which changes the hash-chain format.
- **No real sign-in yet**: `/signin <name> <role>` trusts the typed name. Anyone at the keyboard
  can become owner. Item 47 (passphrase via `mouli-auth`) is open. Idle blanking has no lock for
  the same reason.
- **Wash gaps**: unquoted multi-word secrets, names and addresses, AWS secrets with no keyword,
  non-ASCII emails. The two washers (`mouli-interface`, `mouli-systems`) are near-duplicates.
- **Host-side files are plain**: chat history, exports and screenshots are unencrypted on the data disk.
- **Physical access / offline disk edit** defeats everything above except the chain+checkpoint
  detection, and only when the key is not also taken.
- **Hand-written crypto** (`mouli-crypto`) has test vectors but no independent audit or side-channel measurement.
- **Wi-Fi and the local model stream** were tested with fakes only.

## Order of next work
1. 47 passphrase sign-in (closes the biggest gap: trusted typed identity).
2. 48 role administration, owner only.
3. Key off the device or Ed25519 for checkpoints.
4. Merge the two washers.
5. Timestamp in audit records (format change, needs a decision).
