from webrtc_audio_processing import AP
import numpy as np

print("Testing WebRTC Audio Processing...")
print("=" * 50)

# Create processor
p = AP(enable_ns=True)
p.set_stream_format(16000, 1)
p.set_ns_level(2)

print("✓ Processor created")

# Test with bytes (10ms frame = 160 samples * 2 bytes = 320 bytes)
audio_bytes = b'\x00' * 320  # 10ms silence

try:
    result = p.process_stream(audio_bytes)
    print(f"✓ process_stream works with bytes!")
    print(f"  Input type: {type(audio_bytes)}, length: {len(audio_bytes)}")
    print(f"  Output type: {type(result)}, length: {len(result)}")

    # Convert result back to numpy to verify
    result_array = np.frombuffer(result, dtype=np.int16)
    print(f"  Result array shape: {result_array.shape}")
    print(f"  Has voice: {p.has_voice()}")

except Exception as e:
    print(f"✗ Failed: {e}")

print("\n" + "=" * 50)
print("Test complete!")
