NVCC ?= nvcc
ARCH ?= sm_86
FLAGS ?= -O3 -std=c++17 -lineinfo -Xptxas=-v
SRC = bench.cu v11.cu v19.cu v27.cu v31.cu v32.cu
OBJ = $(SRC:.cu=.o)
bench: $(OBJ)
	$(NVCC) -arch=$(ARCH) $(OBJ) -o $@
%.o: %.cu
	$(NVCC) -arch=$(ARCH) $(FLAGS) -c $< -o $@
clean:
	rm -f $(OBJ) bench
