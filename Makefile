CXX = g++

OPENCV_DIR = C:/OpenCV-MinGW-Build-OpenCV-4.1.0-x64
INC_DIR = $(OPENCV_DIR)/include
LIB_DIR = $(OPENCV_DIR)/x64/mingw/lib

CXXFLAGS = -I"$(INC_DIR)" -Wall -std=c++17

ALL_LIBS := $(wildcard $(LIB_DIR)/libopencv_*.a)
LIBS = -L"$(LIB_DIR)" $(patsubst lib%,-l%,$(notdir $(basename $(ALL_LIBS)))) -static-libgcc -static-libstdc++

all: encoder.exe decoder.exe

encoder.exe: encoder.cpp
	$(CXX) encoder.cpp -o encoder.exe $(CXXFLAGS) $(LIBS)

decoder.exe: decoder.cpp
	$(CXX) decoder.cpp -o decoder.exe $(CXXFLAGS) $(LIBS)

clean:
	rm -f encoder.exe
	rm -f decoder.exe

.PHONY: all clean