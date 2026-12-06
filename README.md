# Face testing on Windows

## Start here

1. On a 64-bit Intel or AMD Windows PC, extract **all** of `FaceTest-Windows.zip`
   to a writable folder with a short path, such as your Documents folder.
   Allow about 1.5 GB of disk space for the extracted files.
2. Open the extracted `FaceTest` folder and double-click **START.bat**.

The ZIP includes Python 3.12, its libraries, and both face models. The app runs
offline using the CPU. No separate Python install is needed.

## Try your face

- In **Showcase**, press **Capture** to inspect detection, alignment, crop and
  embedding output. Press **Retake** to try another pose or lighting condition.
- Click **Switch to Scan**, then **Choose save folder** and **Enroll new person**.
  Use an empty folder of your own and follow the pose prompts until **Scan complete**.
  You can add an optional display name.
- Put separate photos into a test folder. Click **Select test image folder**,
  leave **Score cutoff** blank initially, then click **Run test**.
  Select a result row to inspect its face box. **Print results** writes to the terminal
  and `logs/latest.log`.
- Try front/side views, different lighting and distance, and photos without your face.
  Record unexpected scores, missed detections, errors and whether the pose prompts work.
  A blank cutoff reports the best match; it does not establish a reliable acceptance threshold.

Showcase saves captures and processed pictures under `kepek/landmarking test2/`.
Scan saves photos and embedding vectors in the folder you select. Keep those locally
unless you choose to share them. Logs can contain filenames, names and scores; inspect
the log before sending it back. `logs/latest.log` is overwritten on each launch.

## If something fails

- Close Teams/Zoom or other camera apps and allow desktop camera access in Windows settings.
  The app uses the default webcam (camera index 0).
- If the bundled Python is missing, extract the whole ZIP again into a new folder.
- To test dependencies and model inference without using the webcam, open a terminal
  in this folder and run `START.bat --check`.
- Send the error text or `logs/latest.log` together with your Windows version and webcam model.

## Git and rebuilding the ZIP

For development from Git, install 64-bit Python 3.12 with Tcl/Tk and pip. Put
`yolo11s-pose_widerface.pt` and `w600k_r50.onnx` in `weights/` and run `START.bat`
to install the dependencies into `.venv`.

To rebuild the offline ZIP, run the command below from a working x64 Windows checkout.
Pass the path to your Visual Studio `x64\Microsoft.VC143.CRT` redistributable folder.

```powershell
.venv\Scripts\python.exe build_test_package.py --vc-runtime 'C:\path\to\x64\Microsoft.VC143.CRT'
```

The build uses the current local source, model files and installed libraries.
It packages a portable runtime in `python/` without copying `.venv` itself, your
captures or your saved scans. `SHA256SUMS.json` records the included file hashes.

Model sources and the recognizer's non-commercial research restriction are documented
in [EMBEDDING.md](EMBEDDING.md). This package is intended for this thesis's research testing.
