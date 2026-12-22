"""
Black Hole Merger
----------------------

This script uses STRAUSS (v1.5) to create the black holes merging sequence from 
a Black Hole's Journey.

The final sonification is comprised of three separate layers:

1. The black holes getting closer (represented by a rising synth tone)
2. A whoosh sound representing the more massive black hole (using a lower frequency filter cutoff)
3. A whoosh sound representing the less massive black hole (using a higher frequency filter cutoff)

How to use this script:

You will need to have Python installed as well as the necessary dependencies.

1. To install the dependencies (if you haven't already), run:
'pip install -r requirements.txt'

2. Set the view_plots variable at the top of the script to True/False depending on whether 
you want the data plots to display. Note you will need to close each one as they pop up 
in order for the script to continue running.

3. Run the script directly. If using an IDE, you may see a play button at the top of the file. 
If using the command line, navigate to the directory containing the script and run:
'python black_hole_merger.py' (Windows) or
'python3 black_hole_merger.py' (MacOS/Linux)

4. You can find the generated audio file saved as 'BlackHoleMerger.wav'.

Credit: Thank you to Daniel Hayton for porting this code from STRAUSS v1 to v1.5

"""

# Whether to display data plots (change as applicable)
view_plots = True

import numpy as np
from strauss.audio_figure import AudioFigure
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib as mpl
mpl.use("Tkagg", force=True)
plt.style.use("dark_background")

# Simple simulation

# sim params
mass_ratio = 3

# Global Params for animation
duration = 15.0  # secs
max_visual_hz = 70  # Hz - lower scales slower
base_size = 7e3  # for scatter markers

# simulate (cribbed from this example: https://labcit.ligo.caltech.edu/~ajw/ph4/InspiralExercise_IPythonNotebook.pdf)

# --- Constants in SI units ---
pi = np.pi
c = 299792458.0  # Speed of light (m/s)
Msun = 1.98892e30  # Solar mass (kg)
G = 6.67384e-11  # Gravitational constant (m^3 / (s^2 * kg))

# --- Sampling parameters ---
fsamp = 100  # Sampling rate (Hz)
dt = 1.0 / fsamp  # Time step (s)

# --- Binary parameters (Solar masses) ---
m1 = 1.4
m2 = m1 / mass_ratio
M1 = m1 * Msun
M2 = m2 * Msun
M = M1 + M2  # Total mass
Mu = (M1 * M2) / M  # Reduced mass

# --- Initial conditions ---
Porb0 = 0.1  # Initial orbital period (s)
forb0 = 1.0 / Porb0
fGW0 = 2.0 * forb0  # Initial GW frequency
om0 = 2.0 * pi * forb0
aorb0 = (G * M / om0 ** 2) ** (1.0 / 3.0)  # Kepler's 3rd law for initial separation

# --- Final conditions at ISCO ---
aorbI = 6.0 * G * M / c ** 2

# --- Numerical Evolution ---
aorb = [aorb0]  # List to track orbital separation

# Loop until orbital separation reaches ISCO
while aorb[-1] > aorbI:
    # Virial theorem for total energy
    Etot = -G * Mu * M / (2.0 * aorb[-1])

    # Energy loss due to GWs (quadrupole approximation)
    Edot = -(32.0 / 5.0) * (G ** 4 / c ** 5) * (Mu ** 2 * M ** 3) / (aorb[-1] ** 5)

    # Update total energy for the next time step
    Etot = Etot + Edot * dt

    # Calculate new orbital separation based on the updated energy
    aorbs = -G * Mu * M / (2.0 * Etot)

    # Break the loop if the system inspirals past ISCO
    if aorbs < aorbI:
        break

    aorb.append(aorbs)

# --- Post-Processing ---
aorb = np.array(aorb)
t = np.arange(len(aorb)) * dt
time_array = t.copy()

# Compute GW frequency over time from Kepler's 3rd law
om = np.sqrt(G * M / aorb ** 3)
forb = om / (2.0 * pi)
fGW = 2.0 * forb

# --- Plotting ---
stitl = f"Inspiral for m1 = {m1}, m2 = {m2}"

# 1. Orbital Separation vs Time
if view_plots:
    plt.figure(figsize=(8, 5))
    plt.semilogy(t, aorb / 1e3, color='blue')  # Converted to km for plotting
    plt.xlabel('time (s)')
    plt.ylabel('orbital separation (km)')
    plt.title(stitl)
    plt.grid(True, which="both", ls="--")

# 2. GW Frequency vs Time
if view_plots:
    plt.figure(figsize=(8, 5))
    plt.semilogy(t, fGW, color='blue')
    plt.xlabel('time (s)')
    plt.ylabel('GW frequency, Hz')
    plt.title(stitl)
    plt.grid(True, which="both", ls="--")

# --- 1. Animation Settings ---
fps = 30
duration = 20.0
num_frames = int(fps * duration)

# --- 2. Downsample the Data ---
# Grab evenly spaced indices across the original arrays
indices = np.linspace(0, len(aorb) - 1, num_frames, dtype=int)
aorb_anim = aorb[indices]
forb_anim = forb[indices]  # Using orbital freq (fGW / 2)

# --- 3. Scale for Visual Smoothness (Prevent Aliasing) ---
# Cap the maximum visual rotation at 5 Hz so it looks smooth at 30 fps.
freq_scale = max_visual_hz / np.max(forb_anim)
forb_vis = forb_anim * freq_scale

# Re-integrate the scaled frequency to get a smooth visual phase
dt_anim = duration / num_frames
phase_vis = 2.0 * np.pi * np.cumsum(forb_vis) * dt_anim

# Normalize spatial separation (initial separation = 1.0)
aorb_vis = aorb_anim / aorb_anim[0]

# --- 4. Matplotlib Setup ---
if view_plots:
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')

    # # Create the two white circle markers ('wo')
    # markers, = ax.plot([0,0], [0,0], 'wo', markersize=[80, 80/mass_ratio])
    # Initialize empty scatter plot (c sets the color array)
    scat = ax.scatter([0, 0], [0, 0], c=['white', 'white'],
                      sizes=[base_size, base_size * pow(mass_ratio, -2 / 3)])

    # Set static axes limits based on the normalized initial separation
    max_radius = 1.0 / 1.0
    padding = 0.1
    ax.set_xlim(-(max_radius + padding), max_radius + padding)
    ax.set_ylim(-(max_radius + padding), max_radius + padding)
    ax.set_aspect('equal')  # Keep the orbits perfectly circular
    ax.axis('off')  # Hide axes for a clean void look


    # --- 5. Animation Loop ---
    def update(frame):
        a = aorb_vis[frame]
        phi = phase_vis[frame]

        x = [a / 2.0 * np.cos(phi), -a / 2.0 * np.cos(phi)]
        y = [a / 2.0 * np.sin(phi), -a / 2.0 * np.sin(phi)]

        # Scatter requires an (N, 2) array of coordinates, so we stack them
        coords = np.column_stack((x, y))

        # Update positions and sizes
        scat.set_offsets(coords)

        return scat,


    # Create the animation
    ani = animation.FuncAnimation(
        fig, update, frames=num_frames,
        interval=1000 / fps, blit=False
    )

# converts the phase into multiples (0.x, 1.x, 2.x, 3.x...)
pi_multiples = np.floor(phase_vis / np.pi)

# Find the indices where this value jumps to the next integer.
pi_crossing_indices = np.where(np.diff(pi_multiples) > 0)[0] + 1

# Convert those specific indices into actual timestamps (in seconds)
pi_crossing_times = pi_crossing_indices * dt_anim

# ## Waveform-like with a bit of ringdown

# Mapping a sine to frequency.

extfac = 1.05

# --- 1. Find the exact times of the visual rotations ---
# Using phase_vis, dt_anim, and num_frames from the previous animation script
cycles = np.floor(phase_vis / (2 * np.pi))

# Find the indices where the cycle count increases
trigger_indices = np.where(np.diff(cycles) > 0)[0]

# Convert those indices into exact timestamps (in seconds)
trigger_times = trigger_indices * dt_anim

norm_times = pi_crossing_times / (duration * extfac)

base_note = 'F2'
semitone_range = [0, 24]
ring_frac = 0.001

# add a bit of fake ringdown to this
Next = t.size // int(1 / ring_frac)
t_ext = np.concatenate([t,
                        np.linspace(t[-1] + np.diff(t)[0], t[-1] + Next * np.diff(t)[0],
                                    Next - 1)])
log2_forb = np.log2(forb)
log2_forb_ext = np.concatenate([log2_forb, [log2_forb[-1]] * (Next - 1)])
h_ext = np.concatenate([1. / aorb, np.linspace(1 / aorb[0], 0, Next - 1)])

# and sonify...
afig = AudioFigure(system='mono')
afig.sonify(t_ext, log2_forb_ext, h_ext, style="styles/BH Synth.yml",
            duration=(duration * (1 + ring_frac)), name='inspiral')

# Extra LFO layer

# Create cutoff LFO data
t = np.linspace(0, norm_times[-1], 2000)  # high resolution time array
orbit_index = np.arange(len(norm_times))

# interpolate fractional orbit count
orbit_progress = np.interp(t, norm_times, orbit_index)

phases = (np.pi * orbit_progress, np.pi * (orbit_progress + 1))
names = ("high mass", "low mass")
lfo_arrays = {}

# Sonify
for i in range(0, 2):
    phase = phases[i]
    lfo = np.sin(phase)
    lfo_arrays[names[i]] = lfo.copy()
    afig.sonify(t, lfo, style=f'styles/BH Whoosh ({names[i]}).yml',
                duration=(duration * (1 + ring_frac)), name=names[i])

# plot it
if view_plots:
    plt.figure()
    plt.plot(t, lfo_arrays["high mass"], label="High-mass whoosh")
    plt.plot(t, lfo_arrays["low mass"], label="Low-mass whoosh")
    plt.title("Accelerating LFO")
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.show()

afig.save("BlackHoleMerger.wav")

# Input arrays
time_array                      # The full inspiral time array
aorb                            # Orbital separation over time
fGW                             # Gravitational-wave frequency over time
log2_forb_ext                   # Sonification pitch input
h_ext                           # Sonification volume input
t                               # Time array for the whoosh cutoff LFOs
lfo_arrays["high mass"]         # High-mass whoosh LFO
lfo_arrays["low mass"]          # Low-mass whoosh LFO

# Mapping tables for output arrays
inspiral_table = afig.get_table(name='inspiral', source=0)
high_mass_whoosh_table = afig.get_table(name='high mass', source=0)
low_mass_whoosh_table = afig.get_table(name='low mass', source=0)

# Output arrays
synth_pitch = inspiral_table[('Pitch Shift', '[semitones]')].to_numpy()
synth_volume = inspiral_table[('Volume', '[dB]')].to_numpy()
high_mass_cutoff = high_mass_whoosh_table[('Cutoff Frequency', '[Hz]')].to_numpy()
low_mass_cutoff = low_mass_whoosh_table[('Cutoff Frequency', '[Hz]')].to_numpy()

