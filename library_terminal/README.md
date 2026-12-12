# AirLetters Library Terminal

A contactless library search kiosk for a Windows laptop. The demo catalog contains 15 representative titles. Copy counts, book IDs and shelf codes are demonstration data.

## Set up and start

From the repository root, use 64-bit Python 3.13 and Node.js 24 with `npm.cmd`. Setup installs CPU PyTorch, downloads Google's [Hand Landmarker model](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker), builds the frontend and creates the SQLite database.

```powershell
& .\library_terminal\setup.ps1
& .\library_terminal\.venv\Scripts\python.exe -m library_terminal
```

If PowerShell blocks local scripts, invoke the same setup in a process-scoped shell with `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\library_terminal\setup.ps1`. Open [the local kiosk](http://127.0.0.1:8765/) in one browser tab and press F11 before the audience interaction. For a dedicated Edge window, close any other terminal tab and launch the following from the repository root while the Python server is running.

```powershell
$edge = Join-Path ${env:ProgramFiles(x86)} 'Microsoft\Edge\Application\msedge.exe'
$profile = Join-Path (Get-Location).Path 'library_terminal\.edge-profile'
& $edge --kiosk http://127.0.0.1:8765/ --edge-kiosk-type=fullscreen "--user-data-dir=$profile" --no-first-run
```

`Ctrl+C` stops the server. `--help` lists camera index, capture backend, threshold, dwell, inference thread count, asset paths and port. The server initializes the SQLite seed on startup. Run `python -m library_terminal.init_db --database path/to/catalog.sqlite` with the kiosk interpreter to seed a different database. Existing IDs are preserved on subsequent initialization.

## Live demonstration

1. Close `demo.py`, Windows Camera, and other software that might hold the webcam. Use even front lighting, a quiet background, and keep moving objects out of the frame. Sit about an arm’s length from the webcam and keep your hand out of the frame until **Camera ready** appears.
2. Face an open palm toward the webcam with all four fingers extended. Move the pointer over **Start search** and wait for its ring to fill. Lower or close the palm for at least a quarter second to release the selection latch.
3. Extend your index finger and trace a broad uppercase `D` while keeping the hand in view. Draw for roughly one second and hold still for at least half a second. The screen counts captured frames, shows when it is recognizing, and reports whether the letter was added. Wait for the ready message before writing `U` and `N` or opening your palm. Use **Delete** or **Clear** if a prediction needs correction.
4. Show **Pause** and **Resume** with a palm dwell and release between selections. **Space** inserts a separator after a character. Show that suggestions update as characters arrive. Dwell on **Search** to submit the final query.
5. Dwell on **Dune** among the results, then show its synthetic availability, shelf `FIC-A03`, ISBN, and ID. Dwell on **Back** to return to results. **Back** again reopens the query in the paused state.
6. Dwell on **End session**, lower the palm, then dwell on **Confirm end session**. Start a new session and verify the query is empty.

If the camera fails, check the physical shutter, Windows **Settings → Privacy & security → Camera → Let desktop apps access your camera**, and competing apps. Restart the kiosk. Automatic selection first requests DirectShow and then Media Foundation. Try `--capture-backend msmf` or `--camera 1` when another camera is connected. Inspect [local health](http://127.0.0.1:8765/api/health) for setup status. If a moving hand produces too few captured frames, try a larger stroke first. The original motion threshold of `3500` is configurable with `--motion-threshold`.

## Verification commands

```powershell
$python = '.\library_terminal\.venv\Scripts\python.exe'
& $python -m unittest discover -s library_terminal/tests -v
npm.cmd --prefix library_terminal/frontend run build
# While the live kiosk runs, close its browser tab before checking the WebSocket.
& $python -m library_terminal.live_check --kiosk-port 8765
# Stop the running kiosk first so the check has exclusive camera ownership.
& $python -m library_terminal.live_check
```

The camera check runs the landmark detector on the webcam and feeds one padded camera frame through the actual checkpoint. It checks load, capture, preprocessing and a real forward pass. The six-step demonstration above is the separate human gesture and recognition-accuracy check. The checkpoint's historical validation F1 was reported during training and cannot measure kiosk accuracy.

For explicit UI development, launch `python -m library_terminal --mock --port 8766` from the kiosk environment. Open [the development kiosk](http://127.0.0.1:8766/), click **Start search**, add `DUN` in the development text field, search, open **Dune**, and end the session. Mock mode neither opens the camera nor loads the model. Its development controls and messages are disabled in live mode.

## Architecture

```mermaid
flowchart LR
  Webcam --> Vision[OpenCV acquisition thread]
  Vision --> Motion[MOG2 motion and stroke segmentation]
  Vision --> Hand[MediaPipe landmarks and hand pose]
  Motion --> Engine[Original AirLetters PyTorch worker]
  Hand --> Dwell[Server dwell and target hit testing]
  Engine --> Session[Session state machine]
  Dwell --> Session
  Session --> SQLite[(SQLite book catalog)]
  Session <-->|Loopback WebSocket| UI[React kiosk]
```

- The Windows camera adapter is opened and closed by one thread. Its raw BGR frame supplies both the background mask and the hand detector. Only the display preview and pointer coordinates are mirrored. The browser supplies normalized rectangles for active dwell targets and receives bounded snapshots of the session, current pointer, confidence, and an in-memory camera preview. It never acquires the webcam directly.
- MOG2 uses the demo defaults of history 500, variance threshold 16, shadow threshold 200, and 5 × 5 elliptical opening. During writing, the index fingertip's image motion can also trigger capture when too few pixels move for MOG2. The writing hand can rotate without maintaining a strict index-only pose. Frame capture is spaced by 0.18 seconds. The clip closes after 0.5 seconds of stillness with at least four frames, or when it fills the 16-frame model window. An expiring short clip is discarded. An open palm enters command mode and clears the current clip. The unchanged demo transform receives full RGB frames, resizes to 224 × 224 and applies training normalization. Padding, softmax and logits-to-label mapping all run through the original demo functions.
- One generation changes with each accepted command and session reset. A reservation carries that generation and a monotonic clip ID. Cancelling invalidates its result immediately and retains the lane until the original worker returns. Completion consumes the reservation exactly once. Only confident checkpoint labels `A`–`Z` or `0`–`9` reach the query, so `NOTHING` and `OTHER_THINGS` are rejected. The model's documented fallback mapping and the checkpoint's actual classes differ. The original files are untouched.
- The dwell clock uses timestamps from tracked frames. Gaps and target changes reset dwell progress. Open palm selection takes 0.9 seconds by default, with a longer dwell for clearing or confirming session end. A latch remains engaged after selection until the palm is released. Target layout is accepted only for the current generation and enabled state-machine targets.
- The loopback server runs a single worker and accepts one kiosk connection. Disconnect resets the query and selection. SQLite persists catalog records only. User queries and webcam frames are held in memory during use. `WindowsCamera` and `DemoEngine` implement camera and character engine interfaces. This checkout supplies a PyTorch checkpoint and no existing ONNX artifact, so the Windows runtime uses PyTorch.
