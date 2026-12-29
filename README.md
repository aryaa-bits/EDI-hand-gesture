# SignConnect: ISL sign recognition (Flask + MediaPipe)

Recognises Indian Sign Language signs from your laptop webcam, writes them as a
grammatically correct English sentence and reads it aloud. It only knows the ISL
signs that you record on the **Record signs** page. "Learn ISL" opens the
official portal, https://indiansignlanguage.org/.

## Run it in VS Code (Windows 11)

1. **Unzip** `SignConnect.zip` to e.g. `C:\Users\Patil\Desktop\signconnect`.
2. **Open the folder** in VS Code: File > Open Folder > pick `signconnect`.
3. **Open a terminal**: Terminal > New Terminal (PowerShell).
4. **Make a virtual environment** (keeps this project's packages separate):
   ```powershell
   & 'C:\Users\Patil\AppData\Local\Programs\Python\Python314\python.exe' -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If PowerShell says scripts are disabled, run this once, then activate again:
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
   You should now see `(.venv)` at the start of the terminal line.
5. **Install the packages**:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
6. **Pick the interpreter** in VS Code: press `Ctrl+Shift+P` > "Python: Select Interpreter" >
   choose the one inside `.venv`.
7. **Start the app**:
   ```powershell
   python app.py
   ```
   The first start downloads two small hand/body tracking models from Google (needs internet once).
8. **Open** http://127.0.0.1:5000 in Chrome or Edge. Allow nothing extra: the webcam is used
   by Python, not by the browser. Stop the app with `Ctrl+C` in the terminal.

## First use: build your ISL dataset

1. Go to **Record signs**. Pick a sign, check it on the ISL portal, press **Record take**.
   After the 3-2-1 countdown, sign for 2 seconds. Repeat about 20 times per sign.
   - Letters and numbers: hold the pose still.
   - Words: do the whole movement, starting and ending with hands down.
   - Vary it a little (lighting, distance, a teammate signing) so it works for everyone.
   - Phone videos: **Import video files** (one 2-3 s video = one take), or for a whole folder:
     `python importer.py "C:\path\to\videos"` with one sub-folder per sign (`videos\HELLO\1.mp4`).
2. Press **Train now**. It reports accuracy on takes it had not seen.
   Signs with fewer than 8 takes are left out.
3. Go to **Practise** and sign. Hold each sign about a second.
   - Letters signed one after another are joined into one finger-spelled word.
     Press **End word** to finish it.
   - Drop your hands between two identical signs.
   - If two signs are close, it asks which you meant and remembers your answer.
   - **Speak** reads the English sentence aloud.

## Other pages

- **Text / speech to sign**: type, press **Speak (5 s)** to use the microphone, or upload a 16-bit .wav.
  The sentence is put into ISL order and your recorded clip of each sign plays. Words you have not
  recorded are finger-spelled with your letter clips. The first use of speech downloads a small
  offline Indian-English speech model (about 36 MB).
- **Fun tests**: a sign appears; sign it; 60-second rounds with score and streak.

## Files

| File | What it does |
|---|---|
| `app.py` | Flask website and API |
| `camera.py` | webcam loop: tracking, recording takes, live recognition |
| `landmarks.py` | MediaPipe hands (21 points each) + arms (6 points), drawing |
| `features.py` | turns points into numbers (hand shape, position, movement) |
| `model.py` | dataset on disk, training (scikit-learn SVM), predicting, remembered answers |
| `grammar.py` | ISL order to English sentence, and English to ISL order |
| `session.py` | the sentence being built |
| `speech.py` | offline speech out (pyttsx3) and speech in (Vosk) |
| `importer.py` | turns video files into takes |
| `config.py` | sign list and settings (add signs to `WORDS` here) |

## Adding a new sign

Add it to `WORDS` in `config.py`, restart the app, record ~20 takes, press **Train now**.
If it should change sentences (a new verb or place), add it to the tables in `grammar.py`.

## If something goes wrong

- **"No webcam found"**: close Zoom/Teams/Camera app; or set `CAMERA_INDEX = 1` in `config.py`.
- **`ModuleNotFoundError`**: the `.venv` is not active. Run `.\.venv\Scripts\Activate.ps1` and try again.
- **pip fails on one package**: install the rest one by one; tell us the error. `vosk` and
  `sounddevice` are only needed for speech input; the rest works without them.
- **Wrong signs recognised**: record more takes (also from a teammate), delete bad takes, retrain.
  Make sure your hands, elbows and shoulders are in view.
- **No voice when pressing Speak**: check Windows sound output; voices come from Windows settings.

Data credit: recordings are your own. If you import the INCLUDE or other datasets, credit them
in your report and follow their licences.
