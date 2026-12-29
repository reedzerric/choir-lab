"""Choose a recording and launch the local review interface."""
from pathlib import Path
import sys,subprocess,webbrowser
from datetime import datetime
BASE=Path(__file__).resolve().parent
def main():
    import tkinter as tk
    from tkinter.filedialog import askopenfilename,askdirectory
    w=tk.Tk();w.withdraw()
    if len(sys.argv)>1:
        f=sys.argv[1]
    else:
        f=askopenfilename(title='Select local choir audio or video',filetypes=[('Local recordings','*.wav *.mp4 *.mp3 *.m4a *.webm *.mov *.ogg *.mkv *.aac *.flac *.aiff'),('WAV audio','*.wav')])
    if not f:return
    parent=askdirectory(title='Choose where to create the new review folder')
    if not parent:return
    w.destroy()
    media=Path(f).resolve()
    folder=Path(parent).resolve()/(media.stem[:52]+' analysis '+datetime.now().strftime('%Y%m%d-%H%M%S'))
    subprocess.run([sys.executable,'-B','-X','utf8',str(BASE/'run.py'),str(media),str(folder)],check=True)
    page=folder/'Review.html'
    print('Open',page)
    webbrowser.open(page.as_uri())
if __name__=='__main__':main()
