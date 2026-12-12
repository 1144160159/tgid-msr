# Build packet-processing tools

Requires CMake, a C++23 compiler and PcapPlusPlus. From this directory:

```bash
cmake -S . -B build
cmake --build build --parallel
cp build/1_filter build/1_filter_preserve_link build/3_field_extraction ..
```

Both filter executable names are retained for the dataset entry points. They share `1_filter/1_filter.cpp`, since their previous source copies were identical.
