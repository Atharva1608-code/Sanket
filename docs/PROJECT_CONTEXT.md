# Sanket project context

## Goal
Webcam ASL translator: a person signs and Sanket shows text/speech; later, typed or spoken English is converted back to sign clips. Everything uses hand and body LANDMARKS (MediaPipe), so models are small and run on a CPU laptop.

## Environment
- Laptop: Windows, Python 3.12, mediapipe==0.10.35 (Tasks API only). MediaPipe 1.x and legacy mp.solutions do NOT work for us.
- Cluster: Slurm, partition gpu, 12 h per job, 4 jobs at once, 20 GB storage, internet works inside jobs. TRAINING ONLY from sanket_words.npz. MediaPipe must not be needed there. I run cluster commands myself.

## Words dataset (from ASL Citizen, already built)
- Source: ASL Citizen zip (~48 GB) read remotely with remotezip: RemoteZip(URL, support_suffix_range=False). URL: https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip. Metadata: ASL_Citizen/splits/{train,val,test}.csv with columns Participant ID, Video file, Gloss, ASL-LEX Code. Videos are matched by basename inside the zip. One video is downloaded at a time, converted, then deleted.
- Vocabulary (word -> glosses, lower-case): HELLO:[hello], MY:[my], NAME:[name], TEAM:[team], WE:[we], BUILD:[building, make], PROJECT:[project], ME:[me], YOU:[you], THANK_YOU:[thank you, thank_you, thankyou, thank], LOVE:[love], FOREVER:[forever1, forever2], ALWAYS:[always]. Search hints for missing words: BUILD:[build, construct, make, creat], FOREVER:[forever, ever, perman, eternal]. UNVERIFIED: BUILD merges two possibly different signs ("building" is probably the noun), FOREVER merges two variants.
- Settings: T=32 frames per sample (resampled with np.linspace), STRIDE=2 (MediaPipe on every 2nd frame), MAX_WIDTH=640, hands num_hands=2, hand/pose confidence 0.5, SWAP_HANDS=False, MIN_VIDEOS_WARN=20.
- Feature layout per frame, F=146: [0:63] hand slot 0 (MediaPipe label "Left"), [63:126] hand slot 1 ("Right"), each 21 points x (x,y,z); [126:144] 9 pose points x (x,y) with POSE_IDX=[0,9,10,11,12,13,14,15,16] (nose, mouth L/R, shoulders, elbows, wrists); [144:146] hand-presence flags. Coordinates are in pixels, centred on the shoulder midpoint (pose indices 11,12) and divided by shoulder width; hand z is multiplied by image width before the division.
- Clip files: sanket_data/clips/<WORD>__<video stem>.npz with keys x, word, gloss, signer, split, video, hand_frac (hand_frac = fraction of frames where any hand was found). Consolidated outputs: sanket_words.npz (X, y, signer, split, hand_frac), labels.json, feature_spec.json, meta.csv, failed.csv.
- Existing dataset: X shape (466, 32, 146), 13 words, about 30 clips per word from 27-30 signers; videos per word: ALWAYS 31, BUILD 62, FOREVER 62, HELLO 32, LOVE 30, ME 31, MY 30, NAME 32, PROJECT 31, TEAM 32, THANK_YOU 31, WE 31, YOU 31. Uses the dataset's own signer-disjoint train/val/test splits. 91 clips have hand_frac < 0.3 (hands hard to detect for ME, YOU, THANK_YOU, HELLO, BUILD, MY, WE), but the body was found in almost all frames of those clips. I decided NOT to re-extract.

## Known bug and limitation in the notebook
- BUG: make_landmarkers(det=0.3, pres=0.3) ignores its arguments (0.5 is hard-coded in build()). The existing data was built at 0.5. Fix by wiring the parameters up, with default 0.5, and record the values in feature_spec.json.
- LIMITATION (document only, do not fix): frame_features returns all zeros until the first pose is detected.

## Training spec (words)
Model: LayerNorm(146) -> Linear(146,96)+ReLU -> bidirectional GRU(96) -> mean over time -> Dropout(0.3) -> Linear(192, n_classes). Augmentation: random time crop (80-100% of frames, resampled back to 32), global scale 0.9-1.1 and Gaussian noise (sigma 0.01) on the first 144 features, and with probability 0.5 zero the hand block (0:126) and flags (144:146) on 1-5 random frames. AdamW lr 2e-3, weight decay 1e-2, cosine schedule, batch size 32, 80 epochs, label smoothing 0.1; evaluate val every 5 epochs and keep best-val weights; report test accuracy and per-class report; warn if test accuracy < 2x chance. Option --exclude-low-hand drops training clips with hand_frac < 0.3. Verify no signer appears in more than one split.

## Alphabet plan (Stage 1)
ASL Alphabet dataset (Kaggle, grassknoted): classes A-Z, del, nothing, space; 200x200 images. Hand-only, one hand, 63 features per image (wrist-centred, divided by wrist-to-middle-MCP distance). Single signer and plain background, so own webcam samples will be added later. No digits; digit 8 and an idle class come from my own recordings.

## Not in scope yet
Live webcam recognition and decoder, own recordings, sentence builder, speech output, Streamlit/Flask app, text-to-sign.
