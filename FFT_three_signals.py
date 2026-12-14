
import numpy as np
from matplotlib import pyplot as plt

SAMPLE_RATE = 44100  # Hertz
DURATION = 5  # Seconds

def gen_sine_wave(freq, sample_rate, duration):
  x = np.linspace(0, duration, sample_rate * duration, endpoint=False)
  frequencies = x * freq
  y = np.sin((2 * np.pi) * frequencies)  # 2pi because np.sin takes radians
  return x, y

"""#Mixing Signals

"""

_, a_signal = gen_sine_wave(400, SAMPLE_RATE, DURATION)
_, b_signal = gen_sine_wave(4000, SAMPLE_RATE, DURATION)
b_signal = b_signal * 0.3
_, c_signal = gen_sine_wave(2500, SAMPLE_RATE, DURATION)
c_signal = c_signal * 2

mixed_signal = a_signal + b_signal + c_signal

normalized_signal = np.int16((mixed_signal/ mixed_signal.max()) * 32767)

#Plot the normalized signal
plt.plot(normalized_signal[:1000])
plt.show()


"""#Using the Fast Fourier Transform (FFT)"""

from scipy.fft import rfft, rfftfreq

N = SAMPLE_RATE * DURATION # Number of samples in normalized_tone

yf = rfft(normalized_signal)
xf = rfftfreq(N, 1 / SAMPLE_RATE)

plt.plot(xf, np.abs(yf))
plt.show()

"""###Finding the peaks

Since peaks will not always be as obvious as we have made them in this example there are some coding tricks you can used to detect peaks within you frequency domain graph.

This becomes very helpful when dealing with alot of noise and multiple important frequencies, some examples include ECGs and Vibration sensors (seismology).
"""

import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

mag = np.abs(yf)

f, m = xf, mag

peaks, props = find_peaks(
    m,
    height=0.1 * m.max(),      # relative to the biggest peak
    prominence=0.05 * m.max(), # rejects bumps on the noise floor
    distance=10,
)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(f, m, lw=0.8, color="tab:blue", label="Spectrum")
ax.plot(f[peaks], m[peaks], "rv", ms=8, label="Detected peaks")

for pk in peaks:
    ax.annotate(
        f"{f[pk]:.0f} Hz",
        xy=(f[pk], m[pk]),
        xytext=(0, 8), textcoords="offset points",  # sit above the marker
        ha="center", fontsize=9,
    )

ax.set(title="Detected Peaks", xlabel="Frequency (Hz)", ylabel="Amplitude",
       xlim=(0, 5000), ylim=(0, m.max() * 1.15))
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()

"""###Filtering the Signal"""

# The maximum frequency is half the sample rate
points_per_freq = len(xf) / (SAMPLE_RATE / 2)

# Our target frequency is 4000 Hz
target_idx = int(points_per_freq * 4000)

# Our target frequency is 2500 Hz
target_idx_2 = int(points_per_freq * 2500)

"""##Remove one signal"""

yf[target_idx_2 - 1 : target_idx_2 + 2] = 0

plt.plot(xf, np.abs(yf))
plt.show()

from scipy.fft import irfft

new_sig = irfft(yf)

plt.plot(new_sig[:1000])
plt.show()

"""##Remove the other signal"""

yf[target_idx - 1 : target_idx + 2] = 0


plt.plot(xf, np.abs(yf))
plt.show()

from scipy.fft import irfft

new_sig = irfft(yf)

plt.plot(new_sig[:1000])
plt.show()
