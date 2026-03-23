# DBSCAN Visualizer

A simple GUI for plotting points on a grid and running DBSCAN clustering on them. Built/AI'd this for my CS 1656 class (Introduction to Data Science).

## How to run

You need Python 3 and tkinter.

**1. Clone the repo:**

```bash
git clone https://github.com/thekevindong/DBSCAN-Visualizer.git
cd dbscan-visualizer
```

**2. Install tkinter if you don't have it:**

```bash
# mac
brew install python-tk

# ubuntu/debian
sudo apt-get install python3-tk

# windows - comes with python from python.org
```

**3. Run it:**

```bash
python3 dbscan_visualizer.py
```

Starts with a 16x16 grid. Type a new size and hit Apply to resize (up to 100x100, scrollbars kick in for big grids). Left-click to place/remove points, adjust the sliders, hit Run DBSCAN.

The unit distance slider lets you change how many grid squares equal 1 unit of distance (defaults to 1). Useful if your assignment uses a different scale.