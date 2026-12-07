# Wake word arms on a backend with no local audio

`wake.start` raised out of `_audio_available()` on a headless Linux backend with no
PulseAudio or sound card. Importing `sounddevice` runs `Pa_Initialize()`, which raises
`sounddevice.PortAudioError` — an `Exception` outside the `ImportError`/`OSError` tree
the probe suppressed — so the RPC handler failed and the desktop wake toggle stayed off.

The probe now treats any audio-stack failure as "no local audio" and returns `False`
instead of propagating. `check_wake_word_requirements` reports `audio_available: False`
and, with `wake_word.capture: client`, still answers `available: True`, so a remote
desktop can arm the wake word and stream its own microphone.

Refs #165181
