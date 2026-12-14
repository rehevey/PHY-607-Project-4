import numpy as np
import matplotlib as plt
from scipy.fft import fft, fftfreq
from scipy.signal import windows

plt.rcParams["figure.figsize"] = (12, 4)
plt.rcParams["axes.grid"] = True

# signal parameters
fs = 1000      #sampling rate in Hz
T = 1.0        #duration in seconds
N = int(fs*T)  #total number of samples

t = np.linspace(0, T, N, endpoint=False)  # time axis

import matplotlib.pyplot as plt

f1 = 50    #Hz
signal_pure = np.sin(2 * np.pi * f1 * t)

plt.plot(t[:200], signal_pure[:200])   #show the first 200 ms
plt.title('Pure 50 Hz Sine Wave in Time Domain')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.show()

spectrum = fft(signal_pure)
freqs = fftfreq(N, d=1/fs)

#Keep only positive frequencies, another way of doing rfft
pos_mask = freqs > 0
freqs_pos = freqs[pos_mask]
magnitude = (2/N) * np.abs(spectrum[pos_mask]) #Normalize so amplitude matches input

plt.plot(freqs_pos, magnitude)
plt.title("FFT of Pure 50 Hz Sine Wave in Frequency Domain")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.xlim(0, 200)
plt.show()

np.random.seed(42)

f_fundamental = 24  # Hz -- fundamental (shaft rotation)
f_harmonic = 50     # Hz -- 2nd harmonic (common in imbalance faults)
f_bearing = 113     # Hz -- bearing defect frequency (realistic odd value)

signal_sensor = (
    1.0 * np.sin(2 * np.pi * f_fundamental * t) +
    0.5 * np.sin(2 * np.pi * f_harmonic * t) +
    0.2 * np.sin(2 * np.pi * f_bearing * t) +
    0.8 * np.random.randn(N) # Gaussian noise
)

plt.plot(t[:500], signal_sensor[:500], lw=0.8)
plt.title('Vibration Sensor Signal in Time Domain')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.show()

# FFT of sensor signal (no windowing)

spectrum_sensor = fft(signal_sensor)
magnitude_sensor = (2/N) * np.abs(spectrum_sensor[pos_mask])

plt.plot(freqs_pos, magnitude_sensor, lw=0.8)
plt.title("FFT of Vibration Sensor Signal in Frequency Domain - No Window")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.xlim(0, 300)
plt.show()

window = windows.hann(N)
signal_windowed = signal_sensor * window

spectrum_win = fft(signal_windowed)
magnitude_win = (2/N) * np.abs(spectrum_win[pos_mask])

# Correction factor for Hann window amplitude loss
magnitude_win *= 2

plt.plot(freqs_pos, magnitude_win, lw=0.8)
plt.title("FFT of Vibration Sensor Signal in Frequency Domain - Hann Window")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.xlim(0, 300)
plt.show()

from scipy.signal import find_peaks

peaks, props = find_peaks(magnitude_win, height=0.15, distance=10)

plt.plot(freqs_pos, magnitude_win, lw=0.8, color="tab:blue", label="Spectrum")
plt.plot(freqs_pos[peaks], magnitude_win[peaks], "rv", ms=10, label="Detected")

for pk in peaks:
  plt.annotate(
      f"{freqs_pos[pk]:.0f} Hz",
      xy=(freqs_pos[pk], magnitude_win[pk]),
      xytext=(5, 8), textcoords="offset points", fontsize=9
  )

plt.legend()
plt.title("Detected Peaks")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.xlim(0, 300)
plt.show()

from scipy.signal import find_peaks

peaks, props = find_peaks(magnitude_win, height=0.05, distance=10)

plt.plot(freqs_pos, magnitude_win, lw=0.8, color="tab:blue", label="Spectrum")
plt.plot(freqs_pos[peaks], magnitude_win[peaks], "rv", ms=10, label="Detected")

for pk in peaks:
  plt.annotate(
      f"{freqs_pos[pk]:.0f} Hz",
      xy=(freqs_pos[pk], magnitude_win[pk]),
      xytext=(5, 8), textcoords="offset points", fontsize=9
  )

plt.legend()
plt.title("Detected Peaks")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.xlim(0, 300)
plt.show()
