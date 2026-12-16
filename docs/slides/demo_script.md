# VoxGuard | Five-minute live demonstration

Start the clock with **Studio** on the projector. Stop at **5:00** on the cross-corpus figure. The times below include speech, clicks and playback. A leads the opening and conclusion, B operates the Studio and explains localization, and C interprets the acoustic evidence. A keeps a silent timer visible to all three. Bold text names a control or readout. Quoted text is spoken.

## Act 1 | 0:00–0:55 | A speaks, B operates

**0:00–0:20.** In **Audio input**, choose **Microphone**, set **Duration** to **4 seconds**, then click **Record audio**. When recording starts, A says, “The meeting will begin at four this afternoon.” Let it finish. Recording and file selection both trigger analysis automatically.

A: “You just heard me speak. We know the source because you saw the recording. The system has only the waveform.” Point to **Primary verdict**, **Confidence** and **Mode**. Read the actual label, including a mismatch if one appears.

**0:20–0:45.** If A has supplied an authorized synthetic version of the same line in A's voice, B selects **Upload → Choose file** and opens the prepared clip. A: “This second file uses my voice with my permission. It speaks the same words. The display calls it [read label]. These are predictions on two recordings from a known source.”

If that file is unavailable, B chooses **Presets → azure jenny**. A: “This is an Azure synthetic voice. It is a different speaker and a different recording. We can compare the outputs, but this pair does not test whether the detector recognizes a clone of me.” If microphone access fails as well, use **human male 1** for the genuine clip and introduce it as a recorded human preset.

**0:45–0:55.** B selects **Presets → partial age splice**. A hands over: “What if just one phrase was changed? B, play the part the detectors found.”

## Act 2 | 0:55–2:00 | B speaks and operates

**0:55–1:25.** Show **Spoof timeline**. Click the red peak inside the shaded age interval, pause, then click **1.75–3.25 s** under **Flagged intervals** to play the bounded passage. Leave a brief silence so the audience can hear it.

B: “The age edit actually runs from 1.575 to 3.365 seconds. The flag begins slightly late and ends slightly early. It covers 84 percent of the edit, with an intersection over union of 0.838. The reference times come from the edit record. The detector only received audio.”

**1:25–1:55.** Select **Presets → partial clause splice**. Click **2.25–4.75 s** and play it. Keep this clean preset selected for Acts 3 and 4.

B: “Here the edit runs from 2.15 to 4.20 seconds. We capture 95 percent, but the flag extends beyond the edit, giving an overlap score of 0.750. XLS-R labeled both recordings bona fide from its four-second center crop. Those are two misses. This red trace comes from LFCC and RawNet2: each two-second window takes the lower of their two spoof scores. We move half a second at a time and smooth before flagging.”

**1:55–2:00.** B hands over: “C, what did the acoustic model respond to in that clause?”

## Act 3 | 2:00–2:50 | C speaks, B operates

**2:00–2:25.** Scroll to **Forensic spectrogram**. Point to the frequency scales on **MFCC input** and **LFCC input**. Click **Grad-CAM** to expand the clean clause figure.

C: “These are Mel and linear filterbank energies before conversion to cepstral coefficients. They come from the same audio. Mel allocates more filters to low frequencies. Linear spacing gives the upper band more detail. The overlay shows which regions contributed positively to the LFCC model's spoof score.”

**2:25–2:45.** Click **Close figure**. Point separately to **Frequency-band energy** and **Peak frequency band**.

C: “On this clip, 50.6 percent of the measured spectral energy lies between four and eight kilohertz. The strongest positive attribution is narrower, at seven to seven and a half kilohertz. Energy describes the signal. Attribution describes this model's response. Neither measurement identifies a particular synthesizer.”

**2:45–2:50.** C hands over: “B, keep the clause and change only the channel.”

## Act 4 | 2:50–4:00 | B speaks and operates

**2:50–3:10.** Scroll to **Model arena**. With the **Original channel** active, point across all four cards.

B: “MFCC with LCNN, LFCC with LCNN and RawNet2 label the clean clause spoof. XLS-R with AASIST labels it bona fide at about 99.8 percent confidence. These percentages belong to each card's displayed verdict. The disagreement matters when a single recording contains both genuine and edited speech.”

**3:10–3:32.** Under **Distortion lab**, enable **Telephone · 8 kHz**. Wait until the status changes from **Analyzing** to the channel name before reading the cards.

B: “The telephone simulation reduces the sampling rate to eight kilohertz, so the upper four-to-eight-kilohertz band is lost. On this clause the four labels stay the same. One example cannot tell us the overall effect of a telephone channel.”

**3:32–3:55.** Enable **Additive noise** and confirm **Signal-to-noise ratio (dB)** is 20. Point to the LFCC and RawNet2 rows in the comparison table after the result appears.

B: “The service applies this noise to the original recording. For LFCC, confidence in its original spoof verdict falls from 99.7 percent to about zero. For RawNet2 it falls to about 0.6 percent. Both labels change. The last column measures the change in percentage points.” If live values vary, read the displayed clean and altered values.

**3:55–4:00.** Open **Benchmarks**. B hands over: “A, does this ranking hold across a corpus?”

## Act 5 | 4:00–5:00 | A speaks, B operates

**4:00–4:20.** On **In-domain**, locate RawNet2 and its EER. Switch to **Cross-corpus**, leave the model filter on **All models**, then open **Cross-corpus error rates** at full resolution.

A: “RawNet2 has the lowest equal error rate on ASVspoof 2019 LA evaluation speech, 9.06 percent. Now follow the same systems across recording conditions. Lower on this chart is better.”

**4:20–4:50.** Point to the In-the-Wild and modern TTS groups on the figure.

A: “On 31,779 In-the-Wild recordings, XLS-R achieves 6.35 percent EER. The three smaller models range from 47 to 51 percent. On the smaller Azure and human set, LFCC separates all 120 trials at the equal-error operating point. Those synthetic clips use three voices from one service. This result has a narrower scope.”

**4:50–5:00.** Stay on the chart. A closes: “XLS-R led in the wild and missed both short edits. The local timeline showed us where to listen.” Stop the clock.

## Room setup and fallback

- [ ] **A — voice and permission.** Confirm permission to record and play the speaker's own voice. For the matched comparison, prepare the approved modern synthetic clip of the exact scripted sentence and check playback. If permission or the file is missing, mark the Azure fallback on the cue sheet. The supplied presets contain Azure stock voices.
- [ ] **B — service and warm-up.** Start `python scripts/run_demo.py --mode live`, open `http://127.0.0.1:8000/` and check **API online**, **Mode LIVE** and the device indicator. Run **partial clause splice** once with all four models and play its flagged interval. If using CUDA, confirm the GPU indicator on the presentation laptop. CPU live mode is usable with warmed tabs. The published GPU timing is from an A100 in FP32.
- [ ] **B — standby material.** Keep a second Studio tab on the clean clause and another tab on the full-resolution benchmark figure. Open `.local/defense/VoxGuard_Backup_90s.mp4` in a desktop player. The team keeps this 90-second backup on the presentation laptop, outside Git and the Canvas ZIP. Test image, audio and seeking with the network disconnected. Keep the defense PDF open as a second fallback.
- [ ] **C — room audio and picture.** Set the projector to its native resolution and start at 100% browser zoom. Check chart ticks and table labels from the back row, and adjust zoom as needed. Select the room microphone, allow localhost microphone access, test the four-second take and use the projector's intended audio output. Confirm the audience can hear the short clause without feedback. Silence notifications.
- [ ] **A — switching cue.** For a microphone failure, switch straight to the genuine preset. For a slow request, B uses the prepared tab and identifies it as the previous live run. For a service failure, A announces “This is our recorded live run” and B opens the backup. With less than 90 seconds left, use the relevant excerpt and return to the benchmark figure by 4:50.

## Three-person timed rehearsal record

**Status: pending a complete in-room rehearsal with all three presenters.** Fill this in together after a continuous run using the intended microphone and display.

| Check | Record during the run |
| --- | --- |
| Date, room, presenter roles A / B / C | ______________________________ |
| Device, browser zoom, microphone and room audio | ______________________________ |
| Voice comparison used (matched consented clip or Azure fallback) | ______________________________ |
| Actual end of Acts 1 / 2 / 3 / 4 / 5 | _____ / _____ / _____ / _____ / _____ |
| Both interval clicks audible; clean clause attribution visible | ______________________________ |
| 8 kHz and 20 dB responses; final chart legible | ______________________________ |
| Backup playback and offline switching cue tested | ______________________________ |
| Total elapsed time, stalls, corrections and rerun time | ______________________________ |
| A / B / C confirm the full five-act run | ______________________________ |
