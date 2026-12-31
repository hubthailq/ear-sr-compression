# Measuring latency on an Android phone (second measurement)

**Status: instructions only, not run on any device.** The commands below follow the ncnn documentation; check them
against the version you download and record that version with the numbers.

Goal: a CPU number from a phone, with the same protocol as on the Jetson (input 48×68 at ×4, batch 1, 50 warm-up runs,
500 timed runs, median and 95th percentile). This is a secondary number; the main one remains the Jetson.

## Suggested route: ncnn + `benchncnn` over adb

1. Export ONNX on the computer (already available): `python scripts/export_for_device.py` → `deploy_jetson/onnx/*.onnx`.
2. Convert ONNX to ncnn with `pnnx` (shipped with ncnn):
   `pnnx model.onnx inputshape=[1,3,68,48]` → `model.ncnn.param`, `model.ncnn.bin`.
   If `pnnx` reports an unsupported operator for a model, enter it in the table as "could not be converted", as is done
   for TensorRT. The `reflect` and `replicate` padding types need a separate check: ncnn has a `Padding` layer with three
   types, but the generated `.param` file must be inspected to see that the right type is used.
3. Download the prebuilt `ncnn-android` (it contains `benchncnn`) and push it to the phone:
   `adb push benchncnn /data/local/tmp/ && adb push *.param /data/local/tmp/`
4. Run, for example with 4 threads, big cores, CPU:
   `adb shell "cd /data/local/tmp && ./benchncnn 500 4 2 -1 0 param=model.ncnn.param shape=[48,68,3]"`
   (argument order: loop count, threads, core mode, GPU (−1 is CPU), cooling time; confirm by running `./benchncnn`
   without arguments).
5. `benchncnn` prints min, max, avg. The protocol needs the median and the 95th percentile: if your build does not print
   them, run 5 × 100 loops and report the median of the avg values, noting that this is not the 95th percentile.

## Record with the numbers

Phone and chip; Android version; ncnn version; number of threads and core mode; whether the phone was charging;
temperature (measure after the phone has rested for 5 minutes); FP32 or FP16 (`use_fp16_*` in ncnn is on by default on
ARM).

## Check the output

Before trusting a latency number, compare the ncnn output with PyTorch on one image: the PSNR against the ground truth
should differ by no more than 0.05 dB (the same condition as for TensorRT).
