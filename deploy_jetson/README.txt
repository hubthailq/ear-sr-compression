LATENCY MEASUREMENT ON A JETSON (T3)
====================================

This folder is self-contained: copy it to the Jetson. Neither PyTorch nor the source code of the project is needed.

1. On the training machine (already done if onnx/ contains files):
       python scripts/export_for_device.py
   This creates onnx/*.onnx (opset 13) and onnx/index.json.

2. Copy the whole deploy_jetson folder to the Jetson (scp or USB).

3. On the Jetson, lock the power mode BEFORE measuring:
       sudo nvpmodel -m 0
       sudo jetson_clocks

4. Run:
       python3 bench_trtexec.py --note "Jetson Nano 4GB, JetPack 4.6.1, nvpmodel -m 0, jetson_clocks"

5. Keep latency_trt.csv and the logs/ folder.

Reading the results:
- status = ok            : measured; columns median_ms and p_ms (95th percentile).
- status = build_failed  : TensorRT could not build the engine. For the spanvar_replicate and
                           spanvar_reflect files this answers the question "does the device support
                           this padding type". The error column gives the reason.
- A padding type more than 10% slower than spanvar_zero is dropped from T6 (iv).

NOTE: bench_trtexec.py has not been run on a real device (no Jetson was available when it was written).
If trtexec on your machine prints the Latency line in another form, the columns are empty but the raw logs are
still in logs/.

Android phone: there is no script here; see docs/ANDROID.md.
