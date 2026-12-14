import numpy as np
from matplotlib import pyplot as plt

SAMPLE_RATE = 44100  # Hertz
DURATION = 5  # Seconds

def gen_sine_wave(freq, sample_rate, duration): 
  x = np.linspace(0, duration, sample_rate * duration, endpoint=False)
  frequencies = x * freq
  y = np.sin((2 * np.pi) * frequencies)  # 2pi because np.sin takes radians
  return x, y

# Generate a 2 hertz sine wave that lasts for 5 seconds
x, y = gen_sine_wave(2, SAMPLE_RATE, DURATION)
plt.plot(x, y)
plt.show()

_, a_signal = gen_sine_wave(400, SAMPLE_RATE, DURATION)
_, b_signal = gen_sine_wave(4000, SAMPLE_RATE, DURATION)
b_signal = b_signal * 0.3

mixed_signal = a_signal + b_signal

normalized_signal = np.int16((mixed_signal/ mixed_signal.max()) * 32767)

plt.plot(normalized_signal[:1000])
plt.show()


from scipy.fft import fft, fftfreq

N = SAMPLE_RATE * DURATION # Number of samples in normalized_tone 

yf = fft(normalized_signal)
xf = fftfreq(N, 1 / SAMPLE_RATE)

plt.plot(xf, np.abs(yf))
plt.show()

from scipy.fft import rfft, rfftfreq

N = SAMPLE_RATE * DURATION # Number of samples in normalized_tone 

yf = rfft(normalized_signal)
xf = rfftfreq(N, 1 / SAMPLE_RATE)

plt.plot(xf, np.abs(yf))
plt.show()

# The maximum frequency is half the sample rate
points_per_freq = len(xf) / (SAMPLE_RATE / 2)

# Our target frequency is 4000 Hz
target_idx = int(points_per_freq * 4000)

yf[target_idx - 1 : target_idx + 2] = 0

plt.plot(xf, np.abs(yf))
plt.show()

from scipy.fft import irfft

new_sig = irfft(yf)

plt.plot(new_sig[:1000])
plt.show()

norm_new_sig = np.int16(new_sig * (32767 / new_sig.max()))

