# Microplastic Counter

Counts microplastics in fluorescence microscope images of filter paper.
Everything runs on your own computer.

## Starting it

You need Python 3.9 or newer. Install the libraries once:

    pip install -r requirements.txt

Then double-click **Start Microplastic Counter.command** (or run `python app.py`).

A page opens in your browser at http://127.0.0.1:8765. Keep the terminal
window open while you work and press Ctrl+C in it when you are done.

## The five tabs

- **Count** - press **Upload a folder** (or drag a folder onto the page). The
  pictures are copied into `image folders/<folder name>/` and counted.
  Sub-folders are included, thumbnails are skipped. Folders you uploaded
  before are listed under "Folders uploaded before", so next time you just
  press **Open** instead of uploading again. You can still type a folder path
  under "Or count a folder by typing its path". You get a table per folder and
  can download counts.csv.
- **Review** - check the marks on each image. Click a mark (or press Tab),
  then Y for particle or N for not a particle. Click an empty place to add a
  particle that was missed. Enter saves the image and moves to the next one.
- **Graph** - average microplastics per image, per bottle number or per folder.
  The bottle number is the first part of the folder name (30.8.1 is bottle 30).
- **Train** - teaches the model from the images you saved on the Review tab,
  and shows how well it does on images it has not seen.
- **Guide** - the counting rules and how far to trust the numbers.

## Counting rules

1. Particles that touch, nearly touch or lie on top of each other are counted
   one by one, as long as each one can be seen (its own bright centre, a waist
   in the outline, or a dimmer particle sticking out from under a brighter one).
2. Very faint particles are not counted. Moderately bright ones are.
3. A fibre counts as one, however long it is.
4. A glowing line, boundary or band counts as one.

## How it works

1. `detector.py` looks for spots brighter than the filter around them, at
   three sizes, and groups the ones that touch. Each group is split again
   into separate particles where the brightness dips between two bright
   centres, where the outline has a waist or two notches, or where a dimmer
   shelf sticks out beside a brighter particle. Each spot is then measured,
   including how many pieces its group was split into and how deep the dip
   to its neighbour is, so the model can learn which splits are real. Wide
   glowing bands are found separately and count once.
2. `counting.py` asks the model which spots are real particles and adds them up.
3. `training.py` fits the model on `training_data.csv`, which holds one row
   per spot from every reviewed image. When the detector changes, pressing
   Train first measures every reviewed image again (if the picture is still
   on disk), so old reviews keep teaching the model correctly. An image that
   was reviewed twice under different folder names is only learned once.

Images with a dark background use the trained model. Images where the whole
filter glows green use a simple fixed rule until at least 10 such images
have been reviewed and the model is trained again.

## What is in this folder

Your pictures and results:

| Folder | What is in it |
|---|---|
| `image folders/` | every folder you upload on the page, kept with its sub-folders |
| `marked pictures/` | a copy of each counted picture with the particles circled, plus counts.csv and particles.csv for each folder |
| `check pictures/` | spot-check pictures made by `review.py` |
| `explain/` | figures and scripts used to explain the method in the report |
| `logs/` | old run logs |
| `old versions/` | earlier copies of the program and an older model, kept just in case |

The program (these files find each other by their place, so keep them here):

| File | What it does |
|---|---|
| `Start Microplastic Counter.command` | double-click to start |
| `app.py` | starts the page |
| `page.html` | the page with the five tabs |
| `detector.py` | finds and measures bright spots |
| `counting.py` | counts an image or a folder |
| `training.py` | trains the model |
| `model.pkl` | the trained model (rebuilt automatically if it cannot be read) |
| `training_data.csv` | the reviewed spots the model learns from |
| `reviewed.json` | the marks you saved on the Review tab |
| `results.json` | the last folder that was counted, so the page remembers it |

Helper scripts for big batches (not needed for normal use):

| File | What it does |
|---|---|
| `make_workbook.py` | builds the Excel summary from counts.csv and particles.csv |
| `review.py`, `review_list.py` | make spot-check pictures in `check pictures/` |
| `get_photos.py` | downloads pictures from the shared Google Drive folder |
| `unpack.py`, `pipeline.sh`, `round.sh` | unpack MP_*.tar downloads and count them in rounds |

To count a folder without the page: `python counting.py /path/to/folder`

## Try it with the example photos

The `examples/photos/` folder has three fluorescence microscope photos of
filters (saved as PNG). `examples/marked/` shows the same photos with the
particles the counter found circled.

    python counting.py examples/photos

`get_photos.py` needs the ID of your own Google Drive folder:
`DRIVE_FOLDER=<folder id> python get_photos.py`.
