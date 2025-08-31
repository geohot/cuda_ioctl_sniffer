default: run

out:
	mkdir -p $@

GPU_ARCH = sm_86

out/simple.o: simple.ptx | out
	ptxas $< --gpu-name $(GPU_ARCH) -o $@ #-O1 -v

dump: out/simple.o
	cuobjdump out/simple.o -sass

C_INCLUDE_DIRS = \
  -Iopen-gpu-kernel-modules/kernel-open/common/inc \
  -Iopen-gpu-kernel-modules/kernel-open/nvidia-uvm \
  -Iopen-gpu-kernel-modules/src/common/sdk/nvidia/inc \
  -Iopen-gpu-kernel-modules/src/nvidia/arch/nvalloc/unix/include \
  -Iopen-gpu-kernel-modules

out/gpu_driver: gpu_driver.cc tc_context.cc | out
	clang++ $(C_INCLUDE_DIRS) -DDISABLE_CUDA_SUPPORT $^ -o $@

out/printer.h: | out
	(cd pstruct && python pstruct.py) > $@

out/sniff.so: sniff.cc out/printer.h | out
	clang $(C_INCLUDE_DIRS) -ldl -lstdc++ -lpthread -fno-exceptions -shared -fPIC $< -o $@

out/saxpy: saxpy.cu | out
	nvcc $(C_INCLUDE_DIRS) --keep --keep-dir=out -g $< -o $@ -lcuda -v -arch=$(GPU_ARCH)

out/d2d: d2d.du | out
	nvcc $< -lcuda -o $@

d2d: out/d2d out/sniff.so
	LD_PRELOAD=out/sniff.so out/d2d

cudaless: out/gpu_driver out/sniff.so
	LD_PRELOAD=out/sniff.so out/gpu_driver

run: out/saxpy out/sniff.so
	LD_PRELOAD=out/sniff.so out/saxpy

py-torch-test: out/sniff.so
	LD_PRELOAD=out/sniff.so python3 -i -c "import torch; a = torch.zeros(256,256).cuda(); b = torch.zeros(256,256).cuda(); print('***********\n\n\n\n\n\n\n****MATMUL****'); c = a@b"

py-tinygrad-test: out/sniff.so
	LD_PRELOAD=out/sniff.so python3 -i -c "from tinygrad.runtime.ops_gpu import CLBuffer; import numpy as np; a = CLBuffer.fromCPU(np.zeros(4, np.float32))"

py-cuvid-test: out/sniff.so
	LD_PRELOAD=out/sniff.so CUDA_VISIBLE_DEVICES=0 ~/.pyenv/versions/3.8.10/bin/python3 -c "from xx.uncommon.nv_frame_helpers import NvFrameIterator; import time, sys;\
  a=NvFrameIterator('/home/batman/Downloads/test/realdata/2021-05-17--16-37-20--6/fcamera.hevc', pix_fmt='yuv420p');\
  img=next(a);\
  time.sleep(0.2);\
  print('***********initted************');sys.stdout.flush();\
  b=NvFrameIterator('/home/batman/Downloads/test/realdata/2021-05-17--16-37-20--6/fcamera.hevc', pix_fmt='yuv420p');\
  img2=next(b);\
  print(img2);\
  time.sleep(0.2);\
  print('***********next************');sys.stdout.flush();\
  img3=next(b);\
  print(img3);\
  time.sleep(0.2);\
  print('***********next************');sys.stdout.flush();\
  img4=next(b);\
  print(img4);\
  time.sleep(0.2);\
  print('***********bedtime************');sys.stdout.flush();\
  exit(0)" 2>&1
