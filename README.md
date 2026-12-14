# Seep
Draw walls to guide water into sand and clay to grow seeds. In this soil-physics puzzle game, balance is everything: too little water and seeds wilt, too much and they drown.

## Demo video
Watch the game running: https://youtu.be/tb9p8QCMQgQ

## What it teaches
Soil holds water in the tiny gaps between its grains. Too little and plants wilt, too much and the roots run out of air. Sand drinks fast and drains quickly. Clay drinks slowly and holds water for a long time. Seep simulates this so you can watch water seep through each kind of soil. Hold **M** to see a moisture map of where the water is.

## How to play
- Draw walls with a limited supply of ink to steer the water.
- Press **SPACE** to release the water, then watch it flow.
- Damp soil makes seeds grow. Standing water or soaked soil drowns them.
- Use less ink to earn up to 3 stars per level.

There are 5 levels, from a simple ramp to a level with both sand and clay.

## Controls
| Key | Action |
|---|---|
| Left mouse | Draw a wall |
| Shift + drag | Draw a straight wall |
| Right mouse | Erase a wall |
| SPACE | Release the water |
| Ctrl/Cmd + Z | Undo the last wall |
| H | Show a hint |
| Hold M | Moisture view (see the water flow) |
| R | Restart the level |
| S | Sound on or off |
| F12 | Save a screenshot |
| Esc | Quit |

## Run it
You need Python 3.10 or newer.

**Mac**
```
python3 -m venv venv
source venv/bin/activate
pip install pygame-ce numpy
python3 sandbox.py
```

**Windows**
```
pip install pygame-ce numpy
python sandbox.py
```

On a MacBook, right-click (erase) is a two-finger click on the trackpad.

## How it works
The game is a falling-sand cellular automaton on a 160 x 120 grid. Each soil cell keeps track of whether it is wet. Water is absorbed from the sides and from above, drains downward, spreads sideways, and can leak out at the edge of a sand pile. Clay uses much slower rates for all of these. Each seed checks the 8 cells around it: damp soil makes it grow, while standing water or fully soaked soil slowly drowns it.

## Built with
Python, pygame-ce and NumPy. All graphics and sound effects are generated in code, with no image or audio files.

## Credits and AI disclosure
Designed and built by [your name]. The code was written with the help of Claude (Anthropic), which I used as a coding assistant.
