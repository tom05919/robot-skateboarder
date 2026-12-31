# The video

A skate part that explains itself: slams, spots and an ender filmed on a fisheye, with two shots in the middle that show how it works. Not posted anywhere yet.

Every robot on screen is a recorded attempt, run by a saved policy and judged by `src/events.py`. The pictures use the website's own robot, yard and lens from `site/src`, and are drawn at exact times in a headless Chrome. The sound is built from the recorded contacts, with no samples or music.

```bash
PYTHONPATH=. python video/record.py save            # In the scoring environment. Poses at 400 Hz, to video/data.
node video/render.mjs still "blind@3.8" 1280 720    # One frame, to video/out.
node video/render.mjs film all 1920 1080 60 final   # Every frame.
.venv/bin/python video/sound.py final 60            # Adds the sound and writes video/out/final.mp4.
```

`shots.js` is the film, shot by shot. `record.py` lists the attempts it uses.

**Before posting:** the crowd must be 784 different attempts, not the copies used in the draft. Clear the rights to the April board graphic. Check the "first humanoid tre flip" claim again if a caption uses it.
