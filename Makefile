CXX      ?= g++
HIDDEN   ?= 512          # NNUE accumulator size; must equal --hidden used for training (nnue/train.py)
CXXFLAGS  = -std=c++17 -O3 -march=native -DNDEBUG -DNNUE_HIDDEN=$(HIDDEN) -Wall -Wextra -pthread
SRCS      = main.cpp bitboard.cpp position.cpp movegen.cpp eval.cpp see.cpp tt.cpp movepick.cpp search.cpp uci.cpp nnue.cpp datagen.cpp params.cpp
OBJS      = $(SRCS:.cpp=.o)

chess: $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS)

%.o: %.cpp $(wildcard *.h)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) chess
