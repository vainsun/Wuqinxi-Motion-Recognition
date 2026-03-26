# AI-4-Media-Project-Xuyang-Zhang

Follow the steps in [the project repository setup instructions](https://moodle.arts.ac.uk/mod/page/view.php?id=1374587) on how to setup the repository for your AI 4 Media mini-project.


## Student name: Xuyang Zhang
## Student number: 24014111
## Project title: Five Animals Qigong Interactive Game
## Link to project video recording: https://ual.cloud.panopto.eu/Panopto/Pages/Viewer.aspx?id=b75941bd-e64b-4653-8076-b2a600dd3a93

# Setup instructions:

### Prerequisites

- Python 3.10 or higher
- FFmpeg installed on your system (for GIF animation playback)
- Webcam or camera device
- CUDA-compatible GPU recommended but not required

### Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/five-animals-qigong.git
cd five-animals-qigong
```

2. Create and activate a conda environment:
```bash
conda create -n five_animals python=3.10
conda activate five_animals
```

3. Install required dependencies:
```bash
pip install -r requirements.txt
```

### Running the Application

The repository includes all necessary pre-trained models and generated animations.

To start the recognition system:

```bash
python main.py
```
