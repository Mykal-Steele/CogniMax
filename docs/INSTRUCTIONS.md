> **HISTORICAL DOCUMENT** — This is the original project brief. Some install commands and URLs are stale. For accurate implementation details see `docs/plan.md §4`. Do not follow the install steps here.

---

You will write your code locally using Claude Code to generate the .ipynb file directly, and then you will upload that file to Google Colab to run the actual experiment.Google Colab is required for the execution phase because the maia3 engine needs a GPU to run its neural network predictions efficiently, while Python and Stockfish run on the CPU.  Local Workflow with Claude CodeCreate a new directory on your machine and open Claude Code:Bashmkdir cognimax-experiment

## Local Workflow with Claude Code

Local Workflow with Claude Code  
Create a new directory on your machine and open Claude Code:

```shell
mkdir cognimax-experiment
cd cognimax-experiment
claude
```

Give Claude Code a direct instruction to generate the notebook file:Plaintext

```
Create a Jupyter Notebook file named CogniMax_Experiment.ipynb directly. The notebook must contain markdown sections explaining the project and fully functional Python code cells for a chess engine experiment using python-chess, Stockfish 16+, and maia3. Include sections for Environment Setup, the UCI Bridge, the SCES Algorithm, and the Simulation Loop.
```

## Structure and Content for the Notebook

When Claude Code generates the notebook, it should follow this exact structure based on your research proposal:

### Section 00: Abstract and Objective

Normal chess engines assume their opponent will always make the perfect move, meaning they refuse to set traps. CogniMax uses a model of human behavior to guess what mistakes a real person will make and plays the move most likely to win against that specific skill level. The primary objective is to build the Skill-Conditioned Exploitative Search (SCES) method and measure how much faster it wins compared to a standard engine against different human skill levels.

### Section 01: Methodology and Tech Stack

The project connects two existing, free tools to work together in tandem using a Python script:

* The Scorer (Value Network): Powered by Stockfish 16+ running on the CPU to provide fast, static evaluations (centipawn scores).  
* The Predictor (Policy Network): Powered by the maia3 engine running on the GPU to output dynamic human move probability distributions based on a specified Elo rating.  
* Orchestration: Managed via Python 3 and the python-chess library for board representation and UCI communication.

```py
# Colab cell to install core library dependencies
!pip install python-chess
# Download and set up the Stockfish 16+ Linux binary
!wget https://github.com/official-stockfish/Stockfish/releases/latest/download/stockfish-ubuntu-x86-64-avx2.tar.gz
!tar -xvf stockfish-ubuntu-x86-64-avx2.tar.gz
!mv stockfish/stockfish-ubuntu-x86-64-avx2 ./stockfish_engine
!chmod +x ./stockfish_engine
# Download the maia3 engine binary
!wget https://github.com/CSSLab/maia3/releases/download/v1.0/maia3-linux-amd64 -O maia3_engine
!chmod +x maia3_engine
```

### Section 02: Core SCES Logic and Mathematics

For every move considered, the engine asks Maia for human response probabilities and asks Stockfish for the objective score of those outcomes. By multiplying these, it finds the highest average expected outcome.  
Mathematical Examples:

* Move A (Safe Move): Opponent plays normal move 80% of the time (score 1.0), or another move 20% of the time (score 1.5). $$(0.80 \\times 1.0) \+ (0.20 \\times 1.5) \= \+1.1$$  
* Move B (The Trap): Opponent falls for the trap 90% of the time (score \+8.0), or finds a counter 10% of the time (score \-2.0). $$(0.90 \\times 8\) \+ (0.10 \\times \-2.0) \= \+7.00$$

```py
import chess
import chess.engine

class SCESBridge:
    def __init__(self, stockfish_path, maia_path):
        self.stockfish_path = stockfish_path
        self.maia_path = maia_path
        
    def init_engines(self, target_elo=600):
        self.scorer = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
        self.predictor = chess.engine.SimpleEngine.popen_uci(self.maia_path)
        # Condition the network dynamically for the target rating
        self.predictor.configure({"Elo": target_elo})
```

### Section 03: Performance Optimizations

To handle the massive amount of calculations required by branching probabilities, three technical safeguards are implemented to prevent the engine from freezing:

* Probability Thresholds: Drastically prune the search tree by completely ignoring human moves that Maia says have a chance lower than 2%.  
* Memory Caching: Use Transposition Tables to save calculations and reuse answers if the same board setup is reached via a different move order.  
* Strict Depth Limits: Rigidly limit how many turns ahead the engine looks to keep the workload manageable.

```py
# Optimization variables inside the search loop
PROB_THRESHOLD = 0.02
transposition_table = {}
DEPTH_LIMIT = 3
```

### Section 04: Experiment Simulation Setup

To validate the engine, the testing framework runs automated match blocks:

* Control Baseline: A standard Stockfish engine limited in processing power (nodes/depth) to match the targeted Elo rating.  
* Simulation Phase 1: Baseline Stockfish plays 100 automated games against the maia3 engine configured at 600 Elo.  
* Simulation Phase 2: CogniMax plays 100 automated games against the same 600 Elo range.

Metrics Tracked: Win rates extracted from PGN records, game length (total moves to checkmate), and scaling tests repeated for 1300, 1500, 1700, and 1900 Maia models.

```py
# Simulation execution loop placeholder
def run_simulation(engine_white, engine_black, games=100):
    results = []
    for _ in range(games):
        board = chess.Board()
        while not board.is_game_over():
            # Match execution logic
            pass
        results.append(board.result())
    return results
```

