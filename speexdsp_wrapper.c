/*
 * SpeexDSP Noise Suppression Wrapper
 *
 * Exposes SpeexDSP preprocessing functions for Python via ctypes.
 *
 * Compile with:
 *   gcc -shared -fPIC -o libspeexdsp_wrapper.so speexdsp_wrapper.c -lspeexdsp
 *
 * Or on Ubuntu/Debian first install:
 *   sudo apt-get install libspeexdsp-dev
 */

#include <speex/speex_preprocess.h>
#include <stdlib.h>
#include <string.h>

// Opaque pointer to Speex preprocess state
typedef void* SpeexPreprocessState;

/*
 * Create a new Speex preprocess state.
 *
 * Args:
 *   frame_size: Number of samples per frame (e.g., 320 for 20ms at 16kHz)
 *   sample_rate: Sample rate in Hz (e.g., 16000)
 *
 * Returns:
 *   Pointer to the preprocess state, or NULL on failure.
 */
SpeexPreprocessState* speex_preprocess_create(int frame_size, int sample_rate) {
    SpeexPreprocessState *st = speex_preprocess_state_init(frame_size, sample_rate);
    return st;
}

/*
 * Destroy a Speex preprocess state.
 *
 * Args:
 *   st: Pointer to the preprocess state
 */
void speex_preprocess_destroy(SpeexPreprocessState *st) {
    if (st) {
        speex_preprocess_state_destroy(st);
    }
}

/*
 * Process a frame of audio through SpeexDSP.
 *
 * Args:
 *   st: Pointer to the preprocess state
 *   audio: Audio frame as int16 samples (modified in-place)
 *   frame_size: Number of samples in the frame
 *
 * Returns:
 *   1 if speech is detected, 0 otherwise
 */
int speex_preprocess_process(SpeexPreprocessState *st, short *audio, int frame_size) {
    return speex_preprocess_run(st, audio);
}

/*
 * Set the noise suppression level.
 *
 * Args:
 *   st: Pointer to the preprocess state
 *   noise_suppression: Noise suppression in dB (-30 to 0, higher = more suppression)
 */
void speex_set_noise_suppression(SpeexPreprocessState *st, int noise_suppression) {
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_NOISE_SUPPRESS, &noise_suppression);
}

/*
 * Enable or disable automatic gain control (AGC).
 *
 * Args:
 *   st: Pointer to the preprocess state
 *   enabled: 1 to enable, 0 to disable
 */
void speex_set_agc(SpeexPreprocessState *st, int enabled) {
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_AGC, &enabled);
}

/*
 * Set AGC target gain level.
 *
 * Args:
 *   st: Pointer to the preprocess state
 *   level: Target level in dB (default: 8000 = 30dB)
 */
void speex_set_agc_level(SpeexPreprocessState *st, int level) {
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_AGC_LEVEL, &level);
}

/*
 * Enable or disable voice activity detection (VAD).
 *
 * Args:
 *   st: Pointer to the preprocess state
 *   enabled: 1 to enable, 0 to disable
 */
void speex_set_vad(SpeexPreprocessState *st, int enabled) {
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_VAD, &enabled);
}

/*
 * Enable or disable dereverberation.
 *
 * Args:
 *   st: Pointer to the preprocess state
 *   enabled: 1 to enable, 0 to disable
 */
void speex_set_dereverb(SpeexPreprocessState *st, int enabled) {
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_DEREVERB, &enabled);
}

/*
 * Set dereverberation level.
 *
 * Args:
 *   st: Pointer to the preprocess state
 *   level: Dereverberation level (0 to 1, higher = more)
 */
void speex_set_dereverb_level(SpeexPreprocessState *st, float level) {
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_DEREVERB_LEVEL, &level);
}

/*
 * Set dereverberation decay.
 *
 * Args:
 *   st: Pointer to the preprocess state
 *   decay: Decay value (0 to 1)
 */
void speex_set_dereverb_decay(SpeexPreprocessState *st, float decay) {
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_DEREVERB_DECAY, &decay);
}
