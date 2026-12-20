CXX      ?= g++
HIDDEN   ?= 512          # NNUE accumulator size; must equal --hidden used for training (nnue/train.py)
CXXFLAGS  = -std=c++17 -O3 -march=native -DNDEBUG -DNNUE_HIDDEN=$(HIDDEN) -Wall -Wextra -pthread
SRCS      = main.cpp bitboard.cpp position.cpp movegen.cpp eval.cpp see.cpp tt.cpp movepick.cpp search.cpp uci.cpp nnue.cpp datagen.cpp params.cpp
OBJS      = $(SRCS:.cpp=.o)
TARGET    = chess

# Separate objects so switching targets cannot reuse an incompatible build.
ifeq ($(SYZYGY),1)
TARGET = chess-syzygy
CXXFLAGS += -DAEGIS_SYZYGY -Ithird_party/fathom
OBJS = $(SRCS:.cpp=.tb.o) syzygy.tb.o third_party/fathom/tbprobe.tb.o
endif

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS)

%.o: %.cpp $(wildcard *.h)
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.tb.o: %.cpp $(wildcard *.h) $(wildcard third_party/fathom/*.h)
	$(CXX) $(CXXFLAGS) -c $< -o $@

third_party/fathom/tbprobe.tb.o: $(wildcard third_party/fathom/*.c third_party/fathom/*.h)
	$(CXX) $(CXXFLAGS) -c third_party/fathom/tbprobe.c -o $@

clean:
	rm -f $(OBJS) $(TARGET)
