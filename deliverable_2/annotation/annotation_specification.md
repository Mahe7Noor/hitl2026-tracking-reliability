# Annotation specification — Person Tracking Reliability Assessment

**Deliverable 2 | 19 December 2026 | Project:** HITL Tracking Reliability

## Annotation goal and unit
The objective was to identify unreliable person detection and tracking outputs of a frozen HABBOF YOLO-OBB detector fine-tuned on WEPDTOF, followed by ByteTrack. An item is one 30-frame video clip with predicted oriented bounding boxes and tracking IDs. The human task is clip-level error identification and reliability assessment, not drawing boxes, correcting identities, or calculating HOTA.

## Data and sampling
The baseline was evaluated using WEPDTOF's original person boxes and person IDs in Repair Store, Exhibition, Jewelry Store, Jewelry Store 2 and Tech Store. Initially, 30 candidate clips were selected using high FP/FN rates, candidate identity switches, relatively high reliability and random selection across scenes; the final annotation project contained 20 clips. The sample is deliberately error-enriched rather than representative. Dataset-derived reference counts were withheld from annotators. The public annotation export must use stable clip IDs and pseudonymous worker identifiers.

## Interface and annotation procedure
The task was implemented in Label Studio Community Edition. The final interface displays a single predicted video with colored oriented boxes, tracker IDs and a yellow boundary derived from the scene's ROI map. The original ground-truth boxes and IDs are not displayed. Annotators read the instructions, watch the full clip, pause or replay as needed, and answer each error question before giving an overall reliability and confidence judgment. Each assessment is independent; annotators must not consult others' answers. No technical expertise is required.

**ROI rule:** Evaluate visible people and predictions whose estimated bounding-box centers fall within the yellow outline. A partially inside/outside person is included when their estimated center is inside. If this is ambiguous, mark the affected question Uncertain. Do not treat people outside the ROI as missed detections.

## Labels and decision rules
The five error questions use **Yes** (at least one clearly visible event), **No** (none observed in an assessable clip), or **Uncertain** (insufficient evidence). Multiple errors may occur together.

| Field | Decision rule | Illustrative example |
|---|---|---|
| False positive (extra or duplicate box) | A prediction covers no visible person or duplicates another box for that person. | A box follows an empty chair; two boxes cover one person. |
| False negative (missing person) | An in-scope, clearly visible person has no corresponding prediction. | A person walks inside the ROI without a box. |
| Localization error (incorrect box) | A box corresponds to a person but is visibly displaced, much too large/small, or misses a substantial visible portion. Ignore minor jitter. | A box follows the person but is offset to the side. |
| Identity switch | An identifiable person's ID changes incorrectly, or an ID is reassigned to another person. | ID 5 changes to ID 12 for the same continuously visible person. |
| Fragmentation (interrupted track) | A person's box disappears while the person remains identifiable, then resumes. | ID 5 disappears for several frames and returns while the person remains visible. |
| Overall reliability | Reliable: no meaningful observed errors. Partially reliable: limited errors, generally usable. Unreliable: frequent or consequential errors. Uncertain: insufficient evidence to assess reliability. | A small isolated mistake may remain partially reliable; persistent missing persons may make the result unreliable. |
| Confidence | High: clear evidence; Medium: some doubt; Low: difficult to judge. | A clearly visible error can be assessed with high confidence even if predictions are unreliable. |
| Additional comments (optional) | Describe ambiguity/event with approximate frame or ID if readable. No identifying personal information. | “ID 5 changes around frame 15.” |

The examples are illustrative, not claims about particular evaluated clips. Internal analysis maps the displayed **Partially reliable** choice to `usable`. The original choice values were preserved in the private export.

## Exceptions and ambiguous cases
- A person entering or leaving the ROI may legitimately receive or lose a track; a new ID at entry is not itself an error.
- Full occlusion or movement outside the view is not automatically a false negative or fragmentation. If identity cannot be established, use Uncertain.
- Fragmentation concerns an interruption; identity switching concerns identity consistency. Both may apply if a track resumes under a different ID and identity can be established.
- If the ID is unreadable, use Uncertain for the affected temporal question. If the video cannot play, report the issue rather than guessing.
- Do not infer the original dataset identity or numeric IoU from visual judgment.

## Pilot and revision log
A five-clip self-pilot was conducted (approximately five minutes in total). Detection questions and reliability categories were clear; playback and zoom worked during the pilot. Tracking IDs were partially readable, distinguishing identity switches from fragmentation was difficult, ROI instructions were unclear, and workload was only partially manageable. The interface was revised to show one larger predicted video, temporal-error definitions were clarified, the original ROI boundary was incorporated into clips, and the collection was reduced from 30 to 20 items. The self-pilot provides limited usability evidence; a second independent pilot was not documented. Pilot judgments were kept separate from final responses; whether the first five pilot clips were reused in the final selection remains to be confirmed.

## Collection and quality evaluation
A total of 60 unique worker/clip judgments were obtained: 20 completed clips from each of three annotators. All 20 clips received three judgments and six duplicate worker/clip submissions were excluded by retaining the latest response. Raw pairwise agreement, Cohen's kappa, a quality-screening procedure (duplicate checks, missing/unknown fields, duration and consistency flags), and strict majority voting with at least three votes were used. Ties, uncertainty and incomplete overlap are retained for review. FP, FN and candidate identity-switch judgments were compared with evaluator-derived reference proxies, not expert visual labels. The project author conducted the self-pilot and participated as one of the final annotators; prior familiarity is a possible source of bias. The final analysis is documented in the quality notebook.

## Privacy and reproducibility
The original exports are to be kept private, individual responses preserved, and names, email addresses, token URLs and free-text personal details removed before public sharing. For reproducibility, the exact Label Studio interface XML must accompany the project files. Access to the live temporary ngrok instance depends on the local server remaining available. The optional hybrid routing experiment was deferred, and no changes to tracking accuracy were demonstrated.


