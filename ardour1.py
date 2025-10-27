#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
import time
import random
import logging
import hashlib
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, render_template_string
from flask_cors import CORS
from midiutil import MIDIFile 
import subprocess
import tempfile
import re 
import json 
import numpy as np
from scipy import signal
from scipy.signal import butter, lfilter

# --- START KONFIGURASI APLIKASI ---
SOUNDFONT_PATH = Path(os.getenv('SOUNDFONT_PATH', '/usr/share/sounds/sf2/FluidR3_GM.sf2'))
FLUIDSYNTH_EXE = "fluidsynth"
FFMPEG_EXE = "ffmpeg"
# --- END KONFIGURASI APLIKASI ---

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Inisialisasi Flask app
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

# Setup directories
BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / 'static'
AUDIO_OUTPUT_DIR = STATIC_DIR / 'audio_output'
os.makedirs(AUDIO_OUTPUT_DIR, exist_ok=True)

# ========== ENHANCED AUDIO MASTERING WITH BASS BOOST ==========
class EnhancedAudioMastering:
    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate
        
    def load_audio(self, file_path):
        """Memuat file audio dengan fallback jika librosa error"""
        try:
            import librosa
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            return audio, sr
        except ImportError:
            # Fallback menggunakan soundfile saja
            import soundfile as sf
            audio, sr = sf.read(file_path)
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)  # Convert stereo to mono
            if sr != self.sample_rate:
                # Simple resampling
                ratio = self.sample_rate / sr
                new_length = int(len(audio) * ratio)
                audio = np.interp(
                    np.linspace(0, len(audio)-1, new_length),
                    np.arange(len(audio)),
                    audio
                )
            return audio, self.sample_rate
    
    def normalize_audio(self, audio, target_level=-1.0):
        """Normalisasi level audio yang lebih aman"""
        max_val = np.max(np.abs(audio))
        if max_val > 0 and not np.isnan(max_val) and not np.isinf(max_val):
            gain = 10**((target_level - 20*np.log10(max_val))/20)
            gain = np.clip(gain, 0.1, 10.0)  # Batasi gain
            return audio * gain
        return audio
    
    def strong_bass_boost(self, audio):
        """Boost bass yang kuat untuk sub-bass dan low-end, dirancang untuk efek 'sub' yang terasa."""
        nyquist = self.sample_rate / 2
        
        # Sub-bass enhancement (20-60Hz) - target frekuensi sub yang dalam
        # Menggunakan filter low-shelf atau low-pass dengan boost
        b_subbass, a_subbass = butter(4, 80/nyquist, btype='lowpass') # Low-pass sampai 80Hz untuk memisahkan sub
        subbass_content = lfilter(b_subbass, a_subbass, audio)
        
        # Boost sub-bass dengan gain yang signifikan
        subbass_boosted = subbass_content * 1.5 # Boost 50% untuk 'sub' yang terasa
        
        # Bass enhancement (60-200Hz) - untuk punch dan clarity di area bass
        b_bass, a_bass = butter(2, [60/nyquist, 200/nyquist], btype='band')
        bass_content = lfilter(b_bass, a_bass, audio)
        bass_boosted = bass_content * 1.3 # Boost 30%
        
        # Menggabungkan kembali dengan audio original, lebih menekankan sub-bass
        # Hati-hati dengan clipping, mungkin perlu limiter setelah ini
        return audio + subbass_boosted + bass_boosted
    
    def simple_compressor(self, audio, threshold=-20.0, ratio=2.0):
        """Kompresor sederhana yang lebih stabil"""
        # Mengubah threshold ke linear untuk perhitungan yang akurat
        threshold_linear = 10**(threshold/20)
        
        envelope = np.abs(audio)
        attack = 0.01
        release = 0.1
        attack_coeff = np.exp(-1/(attack * self.sample_rate))
        release_coeff = np.exp(-1/(release * self.sample_rate))
        
        gain_reduction = np.ones_like(envelope)
        current_gain = 1.0
        
        for i in range(len(envelope)):
            if envelope[i] > threshold_linear:
                # Calculate needed gain reduction
                excess_linear = envelope[i] / threshold_linear
                gain_to_apply_linear = 1.0 / (excess_linear ** (1 - (1/ratio)))
                current_gain = current_gain * attack_coeff + gain_to_apply_linear * (1 - attack_coeff)
            else:
                current_gain = current_gain * release_coeff + 1.0 * (1 - release_coeff)
            
            gain_reduction[i] = np.clip(current_gain, 0.1, 1.0) # Pastikan gain tidak terlalu rendah atau tinggi
        
        return audio * gain_reduction
    
    def enhanced_eq(self, audio):
        """Equalizer yang ditingkatkan dengan emphasis pada bass dan clarity"""
        nyquist = self.sample_rate / 2
        
        # Bass frequencies sudah di-handle oleh strong_bass_boost
        
        # Boost presence frequencies (2-4kHz) untuk clarity
        b_presence, a_presence = butter(2, [2000/nyquist, 4000/nyquist], btype='band')
        presence_boost = lfilter(b_presence, a_presence, audio) * 0.25
        
        # Boost air frequencies (8-12kHz) untuk sparkle
        b_air, a_air = butter(2, 8000/nyquist, btype='high')
        air_boost = lfilter(b_air, a_air, audio) * 0.2
        
        return audio + presence_boost + air_boost
    
    def soft_clip(self, audio, threshold=0.8):
        """Soft clipping untuk menambah warmth dan mencegah clipping"""
        return np.tanh(audio * threshold) / threshold
    
    def simple_limiter(self, audio, threshold=0.95):
        """Limiter sederhana"""
        # Mengubah threshold ke linear
        threshold_linear = 10**(threshold/20)
        
        peak = np.max(np.abs(audio))
        if peak > threshold_linear:
            gain = threshold_linear / peak
            return audio * gain
        return audio
    
    def master_audio(self, input_file, output_file):
        """Proses mastering yang ditingkatkan dengan bass boost"""
        try:
            print("Memuat audio untuk mastering...")
            audio, sr = self.load_audio(input_file)
            
            print("Memproses mastering dengan bass enhancement...")
            
            # 1. Normalisasi awal
            audio = self.normalize_audio(audio, -3.0)
            
            # 2. Boost bass yang kuat (ini akan meningkatkan 'sub' secara keseluruhan)
            audio = self.strong_bass_boost(audio)
            
            # 3. Kompresi ringan (setelah bass boost)
            audio = self.simple_compressor(audio, -15.0, 1.8)
            
            # 4. EQ balancing (setelah kompresi)
            audio = self.enhanced_eq(audio)
            
            # 5. Soft clipping untuk warmth dan kontrol dynamic
            audio = self.soft_clip(audio, 0.9)
            
            # 6. Limiter akhir (mencegah clipping dan meningkatkan loudness)
            audio = self.simple_limiter(audio, -0.5) # Menggunakan -0.5dBFS untuk headroom
            
            # 7. Normalisasi final (jika diperlukan setelah limiter)
            audio = self.normalize_audio(audio, -0.1) # Final normalize to almost 0dBFS
            
            # Save hasil
            import soundfile as sf
            sf.write(output_file, audio, sr)
            print(f"Audio berhasil di-master dengan bass boost: {output_file}")
            return True
            
        except Exception as e:
            print(f"Error dalam mastering: {e}")
            # Fallback: copy original file
            shutil.copy2(input_file, output_file)
            return False

# ========== MIDI UTILITIES MAPPING & CONFIG ==========
INSTRUMENTS = {
    'Acoustic Grand Piano': 0, 'Drawbar Organ': 16, 'Nylon String Guitar': 24, 'Steel String Guitar': 25, 
    'Distortion Guitar': 30, 'Overdriven Guitar': 29, 'Clean Electric Guitar': 27,
    'Acoustic Bass': 32, 'Electric Bass pick': 34, 'Synth Bass 1': 38, 'Synth Bass 2': 39,
    'Violin': 40, 'Cello': 42, 'Orchestral Strings': 46, 'String Ensemble 1': 48, 'Synth Strings 1': 50, 
    'Trumpet': 56, 'Trombone': 57,
    'Soprano Sax': 64, 'Tenor Sax': 66, 'Flute': 73, 'Accordion': 21,
    'Square Wave': 80, 'Sawtooth Wave': 81, 'Polysynth Pad': 90,
    'New Age Pad': 88, 'Sitar': 104, 'Banjo': 105, 'Steel Drums': 114, 'Woodblock': 115, 'Taiko Drum': 116,
    'Glockenspiel': 9, 'Fiddle': 41, 'Rock Organ': 17, 'Choir Aahs': 52,
    'Standard Kit': 128,

    # Tambahan instrumen untuk genre baru
    'Shamisen': 106, # Contoh untuk J-Pop/Musik Tradisional Jepang (perlu dicek GM standard)
    'Bagpipe': 109,  # Contoh untuk Celtic
    'Ocarina': 76,   # Contoh untuk Musik Dunia
    'Santur': 107,   # Contoh untuk Timur Tengah
    'Guzheng': 107,  # Contoh jika menggunakan GM standard untuk instrumen yang mirip sitar/zither
    'Erhu': 89,      # Contoh jika menggunakan GM standard untuk instrumen string yang mirip (perlu diuji)
    'Electric Guitar (jazz)': 26, # Clean Electric Guitar (jazz)
}
DRUM_MAPPING = {
    'kick_drum': 36, # Menggunakan 'kick_drum' untuk lebih eksplisit
    'snare_drum': 38, 'closed_hihat': 42, 'open_hihat': 46,
    'crash_cymbal': 49, 'ride_cymbal': 51, 'high_tom': 50, 'mid_tom': 47,
    'low_tom': 45, 'clap': 39, 'rim_shot': 37, 'cowbell': 56, 'low_mid_tom': 43
}
DEFAULT_INSTRUMENTS = {
    'melody': 'Distortion Guitar', 'harmony': 'Orchestral Strings',
    'rhythm': 'Clean Electric Guitar', 'bass': 'Synth Bass 1',  # Changed to Synth Bass for stronger sound
    'percussion': 'Standard Kit'
}
PANPOT_CONFIG = {
    'melody': {'pan': 0, 'volume': 100}, 
    'harmony': {'pan': 30, 'volume': 70},   # Panpot Chord (Harmony) di sebelah kanan tengah
    'rhythm': {'pan': -30, 'volume': 80},   # Panpot Rhythm di sebelah kiri tengah
    'bass': {'pan': 0, 'volume': 110},      # Increased bass volume
    'percussion': {'pan': 0, 'volume': 85}, 
    'drums': {'pan': 0, 'volume': 95}
}

MIDI_CONTROLLERS = {
    'MODULATION': 1, 'PORTAMENTO': 65, 'SUSTAIN': 64, 'REVERB': 91, 
    'CHORUS': 93, 'PHASER': 95, 'DELAY': 94
}

MELODY_STYLES = {
    'catchy': {'description': 'Catchy & Memorable', 'pattern_type': 'hook_based', 'note_density': 'medium', 'rhythm_variation': 'high', 'complexity': 'medium'},
    'flowing': {'description': 'Smooth & Flowing - Legato feel', 'pattern_type': 'legato', 'note_density': 'high', 'rhythm_variation': 'low', 'complexity': 'high'},
    'energetic': {'description': 'Energetic & Rhythmic', 'pattern_type': 'rhythmic', 'note_density': 'high', 'rhythm_variation': 'medium', 'complexity': 'medium'},
    'aggressive': {'description': 'Aggressive & Intense', 'pattern_type': 'intense', 'note_density': 'very_high', 'rhythm_variation': 'high', 'complexity': 'very_high'},
    'arpeggio': {'description': 'Arpeggio-based - Chord-based patterns', 'pattern_type': 'arpeggio', 'note_density': 'medium', 'rhythm_variation': 'medium', 'complexity': 'medium'},
    'ornate': {'description': 'Ornate - Many short fills/trills (Dangdut)', 'pattern_type': 'ornate', 'note_density': 'very_high', 'rhythm_variation': 'very_high', 'complexity': 'very_high'},
    'powerful': {'description': 'Powerful - Long, sustained notes', 'pattern_type': 'long_sustained', 'note_density': 'low', 'rhythm_variation': 'low', 'complexity': 'low'},
    'malmsteen_arpeggio': {'description': 'Neo-Classic Sweep Arpeggio (Fast)', 'pattern_type': 'sweep_arp', 'note_density': 'extreme', 'rhythm_variation': 'low', 'complexity': 'extreme'},
    'ambient_pad': {'description': 'Ambient pad-like melody', 'pattern_type': 'long_sustained', 'note_density': 'low', 'rhythm_variation': 'low', 'complexity': 'low'}, # Untuk Ambient
    'folk_simple': {'description': 'Simple, narrative folk melody', 'pattern_type': 'hook_based', 'note_density': 'medium', 'rhythm_variation': 'medium', 'complexity': 'medium'}, # Untuk Folk
    'latin_rhythmic': {'description': 'Syncopated, danceable Latin melody', 'pattern_type': 'rhythmic', 'note_density': 'high', 'rhythm_variation': 'high', 'complexity': 'medium'}, # Untuk Latin
    'eastern_ornate': {'description': 'Melismatic, intricate Eastern melody', 'pattern_type': 'ornate', 'note_density': 'very_high', 'rhythm_variation': 'very_high', 'complexity': 'very_high'}, # Untuk Musik Dunia Asia/Timur Tengah
    'blues': {'description': 'Bluesy, soulful melody', 'pattern_type': 'hook_based', 'note_density': 'medium', 'rhythm_variation': 'medium', 'complexity': 'medium'},
    'experimental': {'description': 'Unconventional, dissonant, or abstract melody', 'pattern_type': 'random', 'note_density': 'high', 'rhythm_variation': 'high', 'complexity': 'very_high'},
    'syllabic_simple': {'description': 'One note per syllable/word', 'pattern_type': 'syllabic', 'note_density': 'low', 'rhythm_variation': 'low', 'complexity': 'low'}, # MODIFIKASI
}

ENHANCED_SCALES = {
    # Diatonik
    'major': [0, 2, 4, 5, 7, 9, 11],  # W-W-H-W-W-W-H
    'minor_natural': [0, 2, 3, 5, 7, 8, 10],  # W-H-W-W-H-W-W
    'minor_harmonic': [0, 2, 3, 5, 7, 8, 11], # W-H-W-W-H-WH-H (raised 7th)
    'minor_melodic': [0, 2, 3, 5, 7, 9, 11], # W-H-W-W-W-W-H (ascending)
    'minor_melodic_descending': [0, 2, 3, 5, 7, 8, 10], # Same as natural minor (descending)

    # Modes (relative to Major scale, starting from the root of Ionian)
    'ionian': [0, 2, 4, 5, 7, 9, 11],      # Same as Major scale
    'dorian': [0, 2, 3, 5, 7, 9, 10],      # Major with b3, b7
    'phrygian': [0, 1, 3, 5, 7, 8, 10],    # Major with b2, b3, b6, b7
    'lydian': [0, 2, 4, 6, 7, 9, 11],      # Major with #4
    'mixolydian': [0, 2, 4, 5, 7, 9, 10],  # Major with b7
    'aeolian': [0, 2, 3, 5, 7, 8, 10],     # Same as Natural Minor scale
    'locrian': [0, 1, 3, 5, 6, 8, 10],     # Major with b2, b3, b5, b6, b7 (often avoided due to tritone root-fifth)

    # Pentatonik
    'pentatonic_major': [0, 2, 4, 7, 9],    # Major scale without 4th and 7th
    'pentatonic_minor': [0, 3, 5, 7, 10],   # Natural minor scale without 2nd and 6th

    # Blues
    'blues_scale': [0, 3, 5, 6, 7, 10],           # Minor pentatonic + b5 (blue note)

    # Simetris
    'chromatic': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], # All 12 semitones
    'whole_tone': [0, 2, 4, 6, 8, 10],      # Whole steps only
    'diminished_half_whole': [0, 1, 3, 4, 6, 7, 9, 10], # Half-Whole Diminished
    'diminished_whole_half': [0, 2, 3, 5, 6, 8, 9, 11], # Whole-Half Diminished

    # Musik Dunia (Contoh)
    'phrygian_dominant': [0, 1, 4, 5, 7, 8, 10], # Phrygian with a major 3rd (also known as Freygish or Ahava Rabbah)
    'hungarian_minor': [0, 2, 3, 6, 7, 8, 11], # Natural minor with raised 4th and raised 7th
    'hirajoshi_japanese': [0, 2, 3, 7, 8],     # Jepang: Min-Pentatonic-like, used in traditional Japanese music
    'maqam_hijaz_arabic': [0, 1, 4, 5, 7, 8, 11], # Mirip Phrygian Dominant, sering di musik Arab
    'slendro_indonesian': [0, 2, 5, 7, 9],     # Indonesia (Jawa/Bali): kira-kira setara dengan interval ini dalam sistem 12-nada
    'pelog_indonesian': [0, 1, 3, 7, 8]        # Indonesia (Jawa/Bali): kira-kira setara dengan interval ini dalam sistem 12-nada
}

RHYTHM_STYLES = {
    'standard': {'complexity': 'medium', 'density': 0.5, 'velocity': 85},
    'syncopated': {'complexity': 'high', 'density': 0.7, 'velocity': 90},
    'simple': {'complexity': 'low', 'density': 0.3, 'velocity': 80},
    'power_chords': {'complexity': 'low', 'density': 1.0, 'velocity': 100},
    'latin_percussion': {'complexity': 'high', 'density': 0.8, 'velocity': 95}, # Untuk Latin
    'tribal': {'complexity': 'high', 'density': 0.9, 'velocity': 100}, # Untuk Afrika
}

BASS_STYLES = {
    'simple': {'pattern': ['root', 'rest', 'fifth', 'rest'], 'velocity': 100},  # Increased velocity
    'driving': {'pattern': ['root', 'fifth', 'root', 'fifth'], 'velocity': 105},  # Increased velocity
    'syncopated': {'pattern': ['root', 'rest', 'third', 'fifth'], 'velocity': 100},  # Increased velocity
    'walking': {'pattern': ['root', 'third', 'fifth', 'seventh'], 'velocity': 95},
    'reggae_skank': {'pattern': ['rest', 'rest', 'root', 'rest'], 'velocity': 100}, # Untuk Reggae
    'salsa_tumbao': {'pattern': ['root', 'fifth', 'root', 'third'], 'velocity': 105}, # Untuk Salsa
    'experimental': {'pattern': ['root', 'b2', 'b5', '8va'], 'velocity': 90}, # Untuk bass eksperimental
}

# --- CHORD PROGRESSIONS SPESIFIK UNTUK TIAP SECTION ---
DYNAMIC_CHORD_PROGRESSIONS = {
    'major_rich': [
        ['C', 'G', 'Am', 'F'], ['C', 'F', 'G', 'C'], ['C', 'Am', 'Dm', 'G'],
        ['F', 'G', 'Em', 'Am'], ['Am', 'Dm', 'G', 'C'], ['C', 'G/B', 'Am', 'G'],
        ['C', 'F', 'Am', 'G'], ['C', 'Em', 'Am', 'F'], ['G', 'D/F#', 'Em', 'C'],
        ['Cmaj7', 'Dm7', 'Em7', 'Fmaj7'], ['C', 'Am', 'F', 'G'], ['C', 'G', 'C', 'F'],
        ['G', 'D', 'Em', 'C'],
    ],
    'minor_rich': [
        ['Am', 'Em', 'F', 'C'], ['Am', 'Dm', 'G', 'C'],
        ['Am', 'G', 'C', 'F'], ['Dm', 'Am', 'E7', 'Am'],
        ['Am', 'G', 'F', 'E'], ['Cm', 'G', 'Ab', 'Eb'],
        ['Gm', 'Eb', 'Bb', 'F'], ['Am', 'Em', 'Dm', 'Am'],
        ['Em', 'C', 'G', 'D'], ['Dm', 'G', 'C', 'F'],
        ['Am', 'E7', 'Am', 'Dm'], ['Fm', 'Cm', 'G7', 'Cm'],
    ],
    'major_uptempo': [
        ['C', 'G', 'Am', 'Em'], ['G', 'C', 'D', 'G'],
        ['C', 'F', 'G', 'Am'], ['A', 'E', 'F#m', 'D'],
        ['D', 'A', 'Bm', 'G'], ['C', 'G', 'Am', 'F'],
        ['E', 'B', 'C#m', 'A'], ['D', 'G', 'C', 'A'],
        ['G', 'D', 'Em', 'C'], ['A', 'D', 'E', 'A'],
        ['C5', 'G5', 'A5', 'F5'], ['E', 'A', 'D', 'G'],
    ],
    'minor_ballad': [
        ['Am', 'G', 'C', 'F'], ['Em', 'Am', 'D7', 'G'],
        ['Cm', 'Gm', 'Ab', 'Eb'], ['Dm', 'Am', 'Bb', 'F'],
        ['Am', 'G', 'F', 'Em'], ['Fm', 'C7', 'Fm', 'Bb7'],
        ['Am', 'Dm', 'E7', 'Am'], ['Gm', 'Cm', 'F', 'Bb'],
        ['Bm', 'F#m', 'G', 'D'], ['Am', 'Dm', 'G', 'C'],
        ['Em', 'Am', 'B7', 'Em'], ['Cm', 'Ab', 'Eb', 'Bb'],
    ],
    'dangdut': [
        ['Am', 'Dm', 'G', 'C'], ['Cm', 'G7', 'Cm', 'Fm'],
        ['G', 'C', 'G', 'D'], ['Dm', 'Am', 'E7', 'Am'],
        ['A', 'E', 'A', 'D'], ['Am', 'G', 'F', 'E7'],
        ['Cm', 'Bb', 'Eb', 'G7'], ['Em', 'Am', 'D7', 'G'],
        ['C', 'G', 'Am', 'Em'], ['D', 'G', 'A', 'D'],
        ['Am', 'F', 'G', 'C'],
    ],
    'rock_metal': [
        ['E5', 'B5', 'C#5', 'A5'], ['Am', 'G', 'C', 'F'],
        ['Em', 'C', 'G', 'D'], ['C5', 'G5', 'A5', 'F5'],
        ['D5', 'C5', 'G5', 'Bb5'], ['A5', 'G5', 'D5', 'E5'],
        ['Cm', 'G#', 'Eb', 'Bb'], ['E', 'A', 'D', 'G'],
        ['Bm', 'G', 'D', 'A'], ['F#m', 'D', 'A', 'E'],
        ['C#m', 'A', 'E', 'B'],
    ],
    'electronic': [
        ['Cm', 'Ab', 'Eb', 'Bb'], ['Am', 'G', 'F', 'C'],
        ['Fmaj7', 'Am7', 'G6', 'Cmaj7'], ['Dm', 'Am', 'C', 'G'],
        ['Em', 'C', 'G', 'D'], ['Ab', 'Eb', 'Bb', 'Fm'],
        ['G', 'D/F#', 'Em', 'C'], ['C', 'Am', 'F', 'G'],
        ['Cm', 'Bb', 'F', 'Eb'], ['Dm', 'G', 'C', 'F'],
        ['Am', 'Dm', 'Em', 'Am'],
    ],
    'jazz_ska': [
        ['Dm7', 'G7', 'Cmaj7', 'Fmaj7'], ['C', 'A7', 'Dm', 'G7'],
        ['F', 'Bb', 'C7', 'F'], ['Am7', 'D7', 'Gmaj7', 'C7'],
        ['Cm7', 'F7', 'Bbm7', 'Eb7'], ['Bb', 'Eb', 'F', 'Bb'],
        ['Dm7', 'Db7', 'Cmaj7', 'B7'], ['Gmaj7', 'C7', 'Fmaj7', 'Bb7'],
        ['Am', 'Dm', 'G', 'C'], ['C', 'G', 'Am', 'Em'],
        ['Em7(b5)', 'A7(b9)', 'Dm7', 'G7'],
    ],
    'waltz': [
        ['C', 'G', 'C', 'F'], ['Am', 'E7', 'Am', 'Dm'],
        ['G', 'D7', 'G', 'C'], ['C', 'F', 'G7', 'C'],
        ['Dm', 'Gm', 'C7', 'F'], ['Eb', 'Bb', 'Cm', 'F7'],
        ['A', 'E7', 'A', 'D'], ['Cmaj7', 'Fmaj7', 'G7', 'Cmaj7'],
        ['Am', 'Em', 'Am', 'Dm'], ['F', 'C7', 'Gm', 'C7'],
        ['D', 'A7', 'Bm', 'G'],
    ],
    'neo_classic_prog': [
        ['Am', 'G', 'F', 'E7'], ['Em', 'C', 'G', 'D'],
        ['Cm', 'G7', 'Cm', 'Fm'], ['Dm', 'Am', 'E7', 'Am'],
        ['Fm', 'Cm', 'G#', 'D#'], ['Am', 'Em', 'Dm', 'G'],
        ['Bdim', 'E7', 'Am', 'Dm'], ['Cm', 'Ab', 'Eb', 'G7'],
        ['F#m', 'D', 'A', 'E'], ['Am', 'G', 'Dm', 'E7'],
    ],
    # Tambahan untuk genre baru
    'blues_12_bar': [
        ['C7', 'F7', 'C7', 'C7'], # Bar 1-4
        ['F7', 'F7', 'C7', 'C7'], # Bar 5-8
        ['G7', 'F7', 'C7', 'G7']  # Bar 9-12 (Turnaround)
    ],
    'reggae_progression': [ # renamed to avoid conflict
        ['Am', 'G', 'F', 'C'], # Contoh progresi Reggae
        ['Dm', 'Am', 'E7', 'Am'],
    ],
    'salsa_progression': [ # renamed to avoid conflict
        ['Cm7', 'Fm7', 'Bb7', 'Ebmaj7'], # Contoh progresi Jazz/Salsa
        ['Am7b5', 'D7', 'Gm7'],
    ],
    'world_maqam_progression': [ # renamed to avoid conflict
        ['Am', 'Bb', 'E7', 'Am'], # Contoh untuk Maqam Hijaz
        ['Dm', 'Gm', 'C', 'F'],
    ],
    'kpop_progression': [ # renamed to avoid conflict
        ['G', 'D', 'Em', 'C'], # Progresi pop umum
        ['F#m', 'B', 'Em', 'A'],
    ],
    'ambient_pad_progression': [ # renamed to avoid conflict
        ['Cmaj7', 'Gmaj7', 'Am7', 'Fmaj7'], # Progresi lambat dan melayang
        ['Em7', 'Am7', 'Dm7', 'G7'],
    ],
    'epic_orchestral_progression': [ # renamed to avoid conflict
        ['Am', 'G/B', 'C', 'F'], # Heroik, sering di film
        ['Dm', 'Am', 'E7', 'Am'],
    ],
    'chromatic_progression': [ # Untuk Experimental
        ['Cdim', 'Dbdim', 'Ddim', 'Ebdim'],
        ['Caug', 'F#aug', 'Aaug']
    ],

    # Progresi yang lebih spesifik per bagian lagu
    'intro_prog': [
        ['C', 'G', 'Am', 'F'],
        ['Am', 'G', 'F', 'C']
    ],
    'verse_prog': [
        ['C', 'G', 'Am', 'F'],
        ['G', 'C', 'F', 'C']
    ],
    'prechorus_prog': [
        ['F', 'G', 'C', 'Am'],
        ['Dm', 'G', 'C', 'G']
    ],
    'chorus_prog': [
        ['C', 'G', 'Am', 'F'],
        ['C', 'F', 'C', 'G']
    ],
    'bridge_prog': [
        ['Am', 'Em', 'F', 'C'],
        ['G', 'D', 'Em', 'C']
    ],
    'solo_prog': [ # Seringkali sama dengan verse atau chorus, atau lebih dinamis
        ['C', 'G', 'Am', 'F'],
        ['Dm', 'Am', 'G', 'C']
    ],
    'outro_prog': [
        ['C', 'G', 'F', 'C'],
        ['C', 'Cmaj7', 'C6', 'Cmaj7']
    ]
}


POSITIVE_KEYWORDS = ['cinta', 'bahagia', 'semangat', 'party', 'terang', 'senang', 'merdeka', 'gembira', 'sukses', 'ceria', 'yakin', 'terbang', 'indah']
NEGATIVE_KEYWORDS = ['patah', 'sendiri', 'hujan', 'sedih', 'gelap', 'kecewa', 'pisah', 'diam', 'luka', 'pilu', 'gagal', 'menangis', 'sunyi', 'kehancuran']

# --- Tambahkan Fill-in Drum Patterns untuk Transisi ---
FILL_IN_DRUM_PATTERNS = {
    'standard_fill': [
        (0, 'snare_drum', 110), (0.5, 'high_tom', 100), (1.0, 'mid_tom', 100), (1.5, 'low_tom', 100),
        (2.0, 'snare_drum', 115), (2.5, 'snare_drum', 110), (3.0, 'kick_drum', 120), (3.5, 'crash_cymbal', 125)
    ],
    'rock_fill': [
        (0, 'kick_drum', 110), (0.5, 'low_tom', 100), (1.0, 'snare_drum', 115), (1.5, 'mid_tom', 105),
        (2.0, 'kick_drum', 115), (2.5, 'snare_drum', 120), (3.0, 'high_tom', 110), (3.5, 'crash_cymbal', 127)
    ],
    'metal_fill': [
        (0, 'kick_drum', 120), (0.25, 'kick_drum', 120), (0.5, 'snare_drum', 125), (0.75, 'kick_drum', 120),
        (1.0, 'low_tom', 115), (1.25, 'high_tom', 115), (1.5, 'snare_drum', 125), (1.75, 'kick_drum', 120),
        (2.0, 'kick_drum', 120), (2.25, 'kick_drum', 120), (2.5, 'snare_drum', 125), (2.75, 'kick_drum', 120),
        (3.0, 'low_tom', 115), (3.5, 'crash_cymbal', 127)
    ],
    'jazz_fill': [
        (0, 'ride_cymbal', 90), (0.5, 'snare_drum', 80), (1.0, 'high_tom', 85), (1.5, 'snare_drum', 90),
        (2.0, 'mid_tom', 90), (2.5, 'snare_drum', 95), (3.0, 'kick_drum', 100), (3.5, 'crash_cymbal', 100)
    ],
    'electronic_fill': [
        (0, 'kick_drum', 110), (0.5, 'closed_hihat', 90), (1.0, 'snare_drum', 100), (1.5, 'open_hihat', 85),
        (2.0, 'kick_drum', 110), (2.5, 'low_mid_tom', 100), (3.0, 'snare_drum', 110), (3.5, 'crash_cymbal', 100)
    ],
    'latin_fill': [
        (0, 'cowbell', 95), (0.5, 'rim_shot', 100), (1.0, 'low_tom', 90), (1.5, 'mid_tom', 95),
        (2.0, 'high_tom', 100), (2.5, 'snare_drum', 105), (3.0, 'kick_drum', 110), (3.5, 'crash_cymbal', 110)
    ],
    'dangdut_fill': [
        (0, 'kick_drum', 115), (0.5, 'clap', 90), (1.0, 'low_mid_tom', 100), (1.5, 'snare_drum', 120),
        (2.0, 'cowbell', 90), (2.5, 'snare_drum', 115), (3.0, 'kick_drum', 110), (3.5, 'crash_cymbal', 120)
    ],
    # Default fill-in jika genre tidak spesifik
    'default_fill': [
        (0, 'snare_drum', 90), (0.5, 'closed_hihat', 80), (1.0, 'snare_drum', 95), (1.5, 'closed_hihat', 80),
        (2.0, 'kick_drum', 100), (2.5, 'snare_drum', 100), (3.0, 'kick_drum', 105), (3.5, 'crash_cymbal', 110)
    ]
}


GENRE_CONFIGS = {
    # Genre yang sudah ada
    'dangdut': {'tempo_range': (120, 140), 'ts': (4, 4), 'scale': 'pentatonic', 'drum': 'dangdut', 'melody': 'ornate', 'bass': 'syncopated', 'progression': {'INTRO': 'dangdut', 'VERSE': 'dangdut', 'PRE-CHORUS': 'dangdut', 'CHORUS': 'dangdut', 'BRIDGE': 'dangdut', 'SOLO': 'dangdut', 'OUTRO': 'dangdut'}, 'instruments': {'melody': 'Sitar', 'harmony': 'Accordion', 'bass': 'Synth Bass 1'}, 
                'melody_fx_config': {'REVERB': 60, 'DELAY': 40, 'pitch_bend': {'type': 'VIBRATO', 'depth': 40, 'bar_index': 'VERSE'}},
                'ending': {'type': 'FADE_OUT', 'duration_bars': 4}, 'fill_in_style': 'dangdut_fill'},
    'koplo': {'tempo_range': (135, 155), 'ts': (4, 4), 'scale': 'pentatonic', 'drum': 'koplo', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'dangdut', 'VERSE': 'dangdut', 'PRE-CHORUS': 'dangdut', 'CHORUS': 'dangdut', 'BRIDGE': 'dangdut', 'SOLO': 'dangdut', 'OUTRO': 'dangdut'}, 'instruments': {'melody': 'Sawtooth Wave', 'harmony': 'Rock Organ', 'bass': 'Synth Bass 1'},
                'melody_fx_config': {'DELAY': 70, 'CHORUS': 50, 'pitch_bend': {'type': 'VIBRATO', 'depth': 60, 'bar_index': 'CHORUS'}},
                'ending': {'type': 'FADE_OUT', 'duration_bars': 4}, 'fill_in_style': 'dangdut_fill'},
    'rock': {'tempo_range': (120, 160), 'ts': (4, 4), 'scale': 'minor', 'drum': 'rock', 'melody': 'catchy', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_rich', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'minor_rich', 'SOLO': 'rock_metal', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Overdriven Guitar', 'harmony': 'Orchestral Strings', 'bass': 'Synth Bass 1'},
             'melody_fx_config': {'REVERB': 50, 'CHORUS': 40, 'pitch_bend': {'type': 'BEND', 'bar_index': 'BRIDGE', 'depth': 60, 'duration': 0.5}},
             'ending': {'type': 'RITARDANDO', 'duration_bars': 4}, 'fill_in_style': 'rock_fill'}, 
    'metal': {'tempo_range': (140, 200), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'metal', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'neo_classic_prog', 'SOLO': 'neo_classic_prog', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 2'},
              'melody_fx_config': {'REVERB': 70, 'PHASER': 60, 'pitch_bend': {'type': 'BEND', 'bar_index': 'BRIDGE', 'depth': 80, 'duration': 0.75}},
              'ending': {'type': 'RITARDANDO_STOP', 'duration_bars': 4}, 'fill_in_style': 'metal_fill'}, 
    'pop_punk': {'tempo_range': (160, 200), 'ts': (4, 4), 'scale': 'major', 'drum': 'rock', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'minor_rich', 'SOLO': 'major_uptempo', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Rock Organ', 'bass': 'Synth Bass 1'},
                 'melody_fx_config': {'REVERB': 30, 'DELAY': 20, 'pitch_bend': {'type': 'VIBRATO', 'depth': 30, 'bar_index': 'VERSE'}},
                 'ending': {'type': 'SUDDEN_STOP', 'duration_bars': 2}, 'fill_in_style': 'rock_fill'}, 
    'pop': {'tempo_range': (100, 130), 'ts': (4, 4), 'scale': 'major', 'drum': 'pop', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'prechorus_prog', 'CHORUS': 'chorus_prog', 'BRIDGE': 'bridge_prog', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Soprano Sax', 'harmony': 'String Ensemble 1', 'bass': 'Synth Bass 1'},
            'melody_fx_config': {'REVERB': 40, 'CHORUS': 30, 'pitch_bend': {'type': 'VIBRATO', 'depth': 20, 'bar_index': 'CHORUS'}},
            'ending': {'type': 'FADE_OUT', 'duration_bars': 4}, 'fill_in_style': 'standard_fill'},
    'trance': {'tempo_range': (128, 145), 'ts': (4, 4), 'scale': 'minor', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'},
               'melody_fx_config': {'REVERB': 90, 'DELAY': 80, 'PHASER': 50, 'pitch_bend': {'type': 'WAH', 'depth': 40, 'bar_index': 'BRIDGE'}},
               'ending': {'type': 'FILTER_FADE', 'duration_bars': 8}, 'fill_in_style': 'electronic_fill'}, 
    'house': {'tempo_range': (120, 130), 'ts': (4, 4), 'scale': 'major', 'drum': 'electronic', 'melody': 'catchy', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Sawtooth Wave', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'},
              'melody_fx_config': {'REVERB': 30, 'DELAY': 40, 'pitch_bend': {'type': 'WAH', 'depth': 30, 'bar_index': 'VERSE'}},
              'ending': {'type': 'FADE_OUT', 'duration_bars': 8}, 'fill_in_style': 'electronic_fill'},
    'jazz': {'tempo_range': (100, 150), 'ts': (4, 4), 'scale': 'major', 'drum': 'jazz', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Tenor Sax', 'harmony': 'Nylon String Guitar', 'bass': 'Acoustic Bass'},
             'melody_fx_config': {'REVERB': 40, 'pitch_bend': {'type': 'VIBRATO', 'depth': 50, 'bar_index': 'VERSE'}},
             'ending': {'type': 'RITARDANDO', 'duration_bars': 4}, 'fill_in_style': 'jazz_fill'},
    'slow_waltz': {'tempo_range': (80, 100), 'ts': (3, 4), 'scale': 'major', 'drum': 'waltz_slow', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'waltz', 'VERSE': 'waltz', 'PRE-CHORUS': 'waltz', 'CHORUS': 'waltz', 'BRIDGE': 'waltz', 'SOLO': 'waltz', 'OUTRO': 'waltz'}, 'instruments': {'melody': 'Violin', 'harmony': 'Cello', 'bass': 'Acoustic Bass'},
                   'melody_fx_config': {'REVERB': 60, 'CHORUS': 30},
                   'ending': {'type': 'FADE_OUT', 'duration_bars': 6}, 'fill_in_style': 'default_fill'},
    'ska': {'tempo_range': (140, 170), 'ts': (4, 4), 'scale': 'major', 'drum': 'ska', 'rhythm': 'syncopated', 'melody': 'catchy', 'bass': 'walking', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Trombone', 'harmony': 'Trumpet', 'bass': 'Acoustic Bass'},
            'melody_fx_config': {'REVERB': 20, 'pitch_bend': {'type': 'VIBRATO', 'depth': 40, 'bar_index': 'CHORUS'}},
            'ending': {'type': 'SUDDEN_STOP', 'duration_bars': 2}, 'fill_in_style': 'default_fill'},
    'neo_classic_metal': {'tempo_range': (180, 240), 'ts': (4, 4), 'scale': 'harmonic_minor', 'drum': 'metal', 'melody': 'malmsteen_arpeggio', 'bass': 'driving', 'progression': {'INTRO': 'neo_classic_prog', 'VERSE': 'neo_classic_prog', 'PRE-CHORUS': 'neo_classic_prog', 'CHORUS': 'neo_classic_prog', 'BRIDGE': 'neo_classic_prog', 'SOLO': 'neo_classic_prog', 'OUTRO': 'neo_classic_prog'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'String Ensemble 1', 'bass': 'Synth Bass 2'},
                          'melody_fx_config': {'REVERB': 80, 'DELAY': 60, 'CHORUS': 0, 'PHASER': 0, 'pitch_bend': {'type': 'BEND', 'bar_index': 'BRIDGE', 'depth': 100, 'duration': 0.1}},
                          'ending': {'type': 'RITARDANDO_STOP', 'duration_bars': 4}, 'fill_in_style': 'metal_fill'},

    # --- Genre Populer Global (Mainstream) ---
    'contemporary_pop': {'tempo_range': (110, 130), 'ts': (4, 4), 'scale': 'major', 'drum': 'pop', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'prechorus_prog', 'CHORUS': 'chorus_prog', 'BRIDGE': 'bridge_prog', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},
    'synth_pop': {'tempo_range': (115, 140), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Sawtooth Wave', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'electronic_fill'},
    'pop_rock': {'tempo_range': (120, 160), 'ts': (4, 4), 'scale': 'major', 'drum': 'rock', 'melody': 'catchy', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_rich', 'PRE-CHORUS': 'prechorus_prog', 'CHORUS': 'chorus_prog', 'BRIDGE': 'bridge_prog', 'SOLO': 'major_uptempo', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Clean Electric Guitar', 'harmony': 'Rock Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},
    'indie_pop': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'minor_ballad', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_ballad', 'CHORUS': 'minor_rich', 'BRIDGE': 'major_rich', 'SOLO': 'minor_ballad', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'String Ensemble 1', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    'dance_pop': {'tempo_range': (120, 135), 'ts': (4, 4), 'scale': 'minor', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'bubblegum_pop': {'tempo_range': (100, 125), 'ts': (4, 4), 'scale': 'major', 'drum': 'pop', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Glockenspiel', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},

    'rock_n_roll': {'tempo_range': (150, 200), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'rock', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'blues_12_bar', 'VERSE': 'blues_12_bar', 'PRE-CHORUS': 'blues_12_bar', 'CHORUS': 'blues_12_bar', 'BRIDGE': 'blues_12_bar', 'SOLO': 'blues_12_bar', 'OUTRO': 'blues_12_bar'}, 'instruments': {'melody': 'Overdriven Guitar', 'harmony': 'Rock Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},
    'hard_rock': {'tempo_range': (140, 180), 'ts': (4, 4), 'scale': 'blues_scale', 'drum': 'rock', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'rock_metal', 'SOLO': 'rock_metal', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Overdriven Guitar', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},
    'alternative_rock': {'tempo_range': (100, 140), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'rock', 'melody': 'flowing', 'bass': 'driving', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Clean Electric Guitar', 'harmony': 'String Ensemble 1', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},
    'indie_rock': {'tempo_range': (90, 130), 'ts': (4, 4), 'scale': 'major', 'drum': 'standard', 'melody': 'folk_simple', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Steel String Guitar', 'harmony': 'Orchestral Strings', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    'punk_rock': {'tempo_range': (180, 220), 'ts': (4, 4), 'scale': 'major', 'drum': 'rock', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Distortion Guitar', 'bass': 'Electric Bass pick'}, 'ending': {'type': 'SUDDEN_STOP', 'duration_bars': 1}, 'fill_in_style': 'rock_fill'},
    'progressive_rock': {'tempo_range': (90, 180), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'standard', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'neo_classic_prog', 'VERSE': 'neo_classic_prog', 'PRE-CHORUS': 'neo_classic_prog', 'CHORUS': 'neo_classic_prog', 'BRIDGE': 'neo_classic_prog', 'SOLO': 'neo_classic_prog', 'OUTRO': 'neo_classic_prog'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},
    'psychedelic_rock': {'tempo_range': (80, 120), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'standard', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Synth Strings 1', 'bass': 'Acoustic Bass'}, 'melody_fx_config': {'REVERB': 70, 'DELAY': 50, 'PHASER': 80}, 'fill_in_style': 'default_fill'},
    'grunge': {'tempo_range': (80, 130), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'rock', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'rock_metal', 'SOLO': 'rock_metal', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Clean Electric Guitar', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},

    'heavy_metal': {'tempo_range': (150, 200), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'metal', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'neo_classic_prog', 'SOLO': 'neo_classic_prog', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'metal_fill'},
    'thrash_metal': {'tempo_range': (180, 250), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'metal', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'rock_metal', 'SOLO': 'rock_metal', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Distortion Guitar', 'bass': 'Synth Bass 2'}, 'ending': {'type': 'SUDDEN_STOP', 'duration_bars': 1}, 'fill_in_style': 'metal_fill'},
    'death_metal': {'tempo_range': (200, 280), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'metal', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'rock_metal', 'SOLO': 'rock_metal', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Distortion Guitar', 'bass': 'Synth Bass 2'}, 'ending': {'type': 'SUDDEN_STOP', 'duration_bars': 1}, 'fill_in_style': 'metal_fill'},
    'black_metal': {'tempo_range': (180, 260), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'metal', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'rock_metal', 'SOLO': 'rock_metal', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Orchestral Strings', 'bass': 'Synth Bass 2'}, 'melody_fx_config': {'REVERB': 90}, 'fill_in_style': 'metal_fill'},
    'power_metal': {'tempo_range': (160, 220), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'metal', 'melody': 'malmsteen_arpeggio', 'bass': 'driving', 'progression': {'INTRO': 'neo_classic_prog', 'VERSE': 'neo_classic_prog', 'PRE-CHORUS': 'neo_classic_prog', 'CHORUS': 'neo_classic_prog', 'BRIDGE': 'neo_classic_prog', 'SOLO': 'neo_classic_prog', 'OUTRO': 'neo_classic_prog'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'metal_fill'},
    'doom_metal': {'tempo_range': (60, 100), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'rock', 'melody': 'powerful', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Choir Aahs', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},
    'metalcore': {'tempo_range': (140, 200), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'metal', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'rock_metal', 'SOLO': 'rock_metal', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Overdriven Guitar', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'metal_fill'},
    'nu_metal': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'rock', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'rock_metal', 'VERSE': 'rock_metal', 'PRE-CHORUS': 'rock_metal', 'CHORUS': 'rock_metal', 'BRIDGE': 'rock_metal', 'SOLO': 'rock_metal', 'OUTRO': 'rock_metal'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Synth Bass 1', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'rock_fill'},

    'old_school_hiphop': {'tempo_range': (80, 100), 'ts': (4, 4), 'scale': 'pentatonic_minor', 'drum': 'standard', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Synth Bass 1', 'harmony': 'Acoustic Grand Piano', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},
    'gangsta_rap': {'tempo_range': (85, 95), 'ts': (4, 4), 'scale': 'blues_scale', 'drum': 'standard', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Synth Bass 1', 'harmony': 'Orchestral Strings', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},
    'conscious_hiphop': {'tempo_range': (80, 100), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Choir Aahs', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    'trap': {'tempo_range': (130, 160), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'electronic', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Synth Bass 2', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'drill': {'tempo_range': (140, 150), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'electronic', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Synth Bass 2', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'boom_bap': {'tempo_range': (85, 105), 'ts': (4, 4), 'scale': 'pentatonic_minor', 'drum': 'standard', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Acoustic Grand Piano', 'harmony': 'String Ensemble 1', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    'alternative_hiphop': {'tempo_range': (90, 110), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Polysynth Pad', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},

    # --- Musik Elektronik (EDM & Lainnya) ---
    'deep_house': {'tempo_range': (118, 125), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'electronic', 'melody': 'flowing', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Polysynth Pad', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'melody_fx_config': {'REVERB': 80, 'CHORUS': 60}, 'fill_in_style': 'electronic_fill'},
    'progressive_house': {'tempo_range': (125, 130), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'tech_house': {'tempo_range': (125, 130), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Sawtooth Wave', 'harmony': 'Synth Bass 1', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'acid_house': {'tempo_range': (120, 135), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'electronic', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Sawtooth Wave', 'harmony': 'Square Wave', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},

    'minimal_techno': {'tempo_range': (120, 128), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'electronic', 'melody': 'simple', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Synth Bass 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'detroit_techno': {'tempo_range': (125, 140), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'electronic', 'melody': 'flowing', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Polysynth Pad', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'industrial_techno': {'tempo_range': (130, 150), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'electronic', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Synth Bass 2', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},

    'progressive_trance': {'tempo_range': (130, 140), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'}, 'melody_fx_config': {'REVERB': 90, 'DELAY': 80, 'CHORUS': 50}, 'fill_in_style': 'electronic_fill'},
    'psytrance': {'tempo_range': (140, 150), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'electronic', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Sawtooth Wave', 'harmony': 'Synth Bass 2', 'bass': 'Synth Bass 2'}, 'melody_fx_config': {'REVERB': 100, 'DELAY': 90, 'PHASER': 90}, 'fill_in_style': 'electronic_fill'},
    'uplifting_trance': {'tempo_range': (135, 145), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'}, 'melody_fx_config': {'REVERB': 90, 'DELAY': 70, 'MODULATION': 80}, 'fill_in_style': 'electronic_fill'},

    'dubstep': {'tempo_range': (130, 145), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'electronic', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Synth Bass 2', 'harmony': 'Square Wave', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'drum_and_bass': {'tempo_range': (160, 180), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Synth Bass 2', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'uk_garage': {'tempo_range': (130, 135), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'electronic', 'melody': 'catchy', 'bass': 'syncopated', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Polysynth Pad', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'electronic_fill'},
    'grime': {'tempo_range': (130, 140), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'electronic', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Synth Bass 2', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},

    'ambient': {'tempo_range': (60, 100), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'none', 'melody': 'ambient_pad', 'bass': 'simple', 'progression': {'INTRO': 'ambient_pad_progression', 'VERSE': 'ambient_pad_progression', 'PRE-CHORUS': 'ambient_pad_progression', 'CHORUS': 'ambient_pad_progression', 'BRIDGE': 'ambient_pad_progression', 'SOLO': 'ambient_pad_progression', 'OUTRO': 'ambient_pad_progression'}, 'instruments': {'melody': 'New Age Pad', 'harmony': 'Synth Strings 1', 'rhythm': 'New Age Pad', 'bass': 'Synth Bass 1'}, 'melody_fx_config': {'REVERB': 120, 'CHORUS': 80, 'DELAY': 60}, 'ending': {'type': 'FADE_OUT', 'duration_bars': 8}, 'fill_in_style': 'default_fill'},
    'downtempo_chillout': {'tempo_range': (80, 110), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'ambient_pad_progression', 'VERSE': 'ambient_pad_progression', 'PRE-CHORUS': 'ambient_pad_progression', 'CHORUS': 'ambient_pad_progression', 'BRIDGE': 'ambient_pad_progression', 'SOLO': 'ambient_pad_progression', 'OUTRO': 'ambient_pad_progression'}, 'instruments': {'melody': 'Polysynth Pad', 'harmony': 'Synth Strings 1', 'bass': 'Acoustic Bass'}, 'melody_fx_config': {'REVERB': 70, 'DELAY': 40}, 'fill_in_style': 'default_fill'},
    'idm': {'tempo_range': (90, 160), 'ts': (4, 4), 'scale': 'minor_melodic', 'drum': 'electronic', 'melody': 'arpeggio', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 2'}, 'melody_fx_config': {'PHASER': 70, 'DELAY': 60}, 'fill_in_style': 'electronic_fill'},
    'synthwave': {'tempo_range': (100, 120), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Sawtooth Wave', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'melody_fx_config': {'CHORUS': 80, 'DELAY': 50}, 'fill_in_style': 'electronic_fill'},
    'hardstyle': {'tempo_range': (150, 160), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'electronic', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'electronic', 'VERSE': 'electronic', 'PRE-CHORUS': 'electronic', 'CHORUS': 'electronic', 'BRIDGE': 'electronic', 'SOLO': 'electronic', 'OUTRO': 'electronic'}, 'instruments': {'melody': 'Square Wave', 'harmony': 'Synth Bass 2', 'bass': 'Synth Bass 2'}, 'melody_fx_config': {'PHASER': 90, 'DELAY': 80}, 'fill_in_style': 'electronic_fill'},

    # --- Akar Musik Modern (Blues, Jazz, R&B) ---
    'delta_blues': {'tempo_range': (60, 90), 'ts': (4, 4), 'scale': 'blues_scale', 'drum': 'standard', 'melody': 'blues', 'bass': 'walking', 'progression': {'INTRO': 'blues_12_bar', 'VERSE': 'blues_12_bar', 'PRE-CHORUS': 'blues_12_bar', 'CHORUS': 'blues_12_bar', 'BRIDGE': 'blues_12_bar', 'SOLO': 'blues_12_bar', 'OUTRO': 'blues_12_bar'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Acoustic Grand Piano', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'default_fill'},
    'chicago_blues': {'tempo_range': (80, 120), 'ts': (4, 4), 'scale': 'blues_scale', 'drum': 'standard', 'melody': 'blues', 'bass': 'walking', 'progression': {'INTRO': 'blues_12_bar', 'VERSE': 'blues_12_bar', 'PRE-CHORUS': 'blues_12_bar', 'CHORUS': 'blues_12_bar', 'BRIDGE': 'blues_12_bar', 'SOLO': 'blues_12_bar', 'OUTRO': 'blues_12_bar'}, 'instruments': {'melody': 'Electric Guitar (jazz)', 'harmony': 'Drawbar Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'default_fill'},
    'electric_blues': {'tempo_range': (90, 130), 'ts': (4, 4), 'scale': 'blues_scale', 'drum': 'rock', 'melody': 'blues', 'bass': 'driving', 'progression': {'INTRO': 'blues_12_bar', 'VERSE': 'blues_12_bar', 'PRE-CHORUS': 'blues_12_bar', 'CHORUS': 'blues_12_bar', 'BRIDGE': 'blues_12_bar', 'SOLO': 'blues_12_bar', 'OUTRO': 'blues_12_bar'}, 'instruments': {'melody': 'Overdriven Guitar', 'harmony': 'Rock Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},
    'blues_rock': {'tempo_range': (100, 150), 'ts': (4, 4), 'scale': 'blues_scale', 'drum': 'rock', 'melody': 'aggressive', 'bass': 'driving', 'progression': {'INTRO': 'blues_12_bar', 'VERSE': 'blues_12_bar', 'PRE-CHORUS': 'blues_12_bar', 'CHORUS': 'blues_12_bar', 'BRIDGE': 'blues_12_bar', 'SOLO': 'blues_12_bar', 'OUTRO': 'blues_12_bar'}, 'instruments': {'melody': 'Distortion Guitar', 'harmony': 'Rock Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},
    
    'swing': {'tempo_range': (120, 180), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'jazz', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Trumpet', 'harmony': 'Acoustic Grand Piano', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'jazz_fill'},
    'bebop': {'tempo_range': (180, 250), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'jazz', 'melody': 'energetic', 'bass': 'walking', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Tenor Sax', 'harmony': 'Acoustic Grand Piano', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'jazz_fill'},
    'cool_jazz': {'tempo_range': (100, 140), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'jazz', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Flute', 'harmony': 'Acoustic Grand Piano', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'jazz_fill'},
    'free_jazz': {'tempo_range': (80, 200), 'ts': (4, 4), 'scale': 'chromatic', 'drum': 'experimental', 'melody': 'experimental', 'bass': 'experimental', 'progression': {'INTRO': 'chromatic_progression', 'VERSE': 'chromatic_progression', 'PRE-CHORUS': 'chromatic_progression', 'CHORUS': 'chromatic_progression', 'BRIDGE': 'chromatic_progression', 'SOLO': 'chromatic_progression', 'OUTRO': 'chromatic_progression'}, 'instruments': {'melody': 'Tenor Sax', 'harmony': 'Acoustic Grand Piano', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'electronic_fill'}, # Menggunakan drum style 'experimental'
    'jazz_fusion': {'tempo_range': (120, 180), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Electric Guitar (jazz)', 'harmony': 'Synth Strings 1', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'electronic_fill'},
    'acid_jazz': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'electronic', 'melody': 'syncopated', 'bass': 'driving', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Soprano Sax', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'electronic_fill'},
    
    'classic_rnb': {'tempo_range': (80, 110), 'ts': (4, 4), 'scale': 'major', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Soprano Sax', 'harmony': 'Drawbar Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'standard_fill'},
    'contemporary_rnb': {'tempo_range': (110, 130), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'electronic', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'electronic_fill'},

    'motown': {'tempo_range': (110, 140), 'ts': (4, 4), 'scale': 'major', 'drum': 'standard', 'melody': 'catchy', 'bass': 'walking', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Trumpet', 'harmony': 'String Ensemble 1', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'standard_fill'},
    'memphis_soul': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'blues_scale', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'blues_12_bar', 'VERSE': 'blues_12_bar', 'PRE-CHORUS': 'blues_12_bar', 'CHORUS': 'blues_12_bar', 'BRIDGE': 'blues_12_bar', 'SOLO': 'blues_12_bar', 'OUTRO': 'blues_12_bar'}, 'instruments': {'melody': 'Tenor Sax', 'harmony': 'Drawbar Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'standard_fill'},
    'neo_soul': {'tempo_range': (70, 100), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'standard', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Polysynth Pad', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    
    'funk': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'funk', 'melody': 'syncopated', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Soprano Sax', 'harmony': 'Clean Electric Guitar', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'standard_fill'},
    'deep_funk': {'tempo_range': (90, 110), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'funk', 'melody': 'syncopated', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Tenor Sax', 'harmony': 'Drawbar Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'standard_fill'},
    'p_funk': {'tempo_range': (100, 120), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'funk', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Synth Bass 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},

    # --- Musik Country, Folk, & Tradisional (Barat) ---
    'bluegrass': {'tempo_range': (140, 200), 'ts': (4, 4), 'scale': 'pentatonic_major', 'drum': 'none', 'melody': 'energetic', 'bass': 'walking', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Banjo', 'harmony': 'Fiddle', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'default_fill'}, # Perlu drum 'none'
    'honky_tonk': {'tempo_range': (120, 160), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'standard', 'melody': 'catchy', 'bass': 'walking', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Acoustic Grand Piano', 'harmony': 'Nylon String Guitar', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    'country_pop': {'tempo_range': (100, 130), 'ts': (4, 4), 'scale': 'major', 'drum': 'pop', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Steel String Guitar', 'harmony': 'String Ensemble 1', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    'outlaw_country': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'standard', 'melody': 'folk_simple', 'bass': 'walking', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Steel String Guitar', 'harmony': 'Nylon String Guitar', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'standard_fill'},
    'americana': {'tempo_range': (80, 120), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'standard', 'melody': 'folk_simple', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Steel String Guitar', 'harmony': 'Fiddle', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    
    'american_folk': {'tempo_range': (70, 110), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'none', 'melody': 'folk_simple', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Acoustic Grand Piano', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'default_fill'},
    'british_folk': {'tempo_range': (60, 100), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'none', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Accordion', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'default_fill'},
    'folk_rock': {'tempo_range': (90, 130), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'rock', 'melody': 'folk_simple', 'bass': 'driving', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Steel String Guitar', 'harmony': 'String Ensemble 1', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'rock_fill'},
    'contemporary_folk': {'tempo_range': (80, 120), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'standard', 'melody': 'folk_simple', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Cello', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},

    # --- Musik Latin & Karibia ---
    'salsa_latin': {'tempo_range': (160, 200), 'ts': (4, 4), 'scale': 'phrygian_dominant', 'drum': 'latin_percussion', 'melody': 'latin_rhythmic', 'bass': 'salsa_tumbao', 'progression': {'INTRO': 'salsa_progression', 'VERSE': 'salsa_progression', 'PRE-CHORUS': 'salsa_progression', 'CHORUS': 'salsa_progression', 'BRIDGE': 'salsa_progression', 'SOLO': 'salsa_progression', 'OUTRO': 'salsa_progression'}, 'instruments': {'melody': 'Trumpet', 'harmony': 'Accordion', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'latin_fill'},
    'cumbia': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'latin_percussion', 'melody': 'latin_rhythmic', 'bass': 'syncopated', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Accordion', 'harmony': 'Flute', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'latin_fill'},
    'reggaeton': {'tempo_range': (90, 100), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Synth Bass 2', 'harmony': 'Square Wave', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'bossa_nova': {'tempo_range': (120, 140), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'jazz', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'jazz_ska', 'VERSE': 'jazz_ska', 'PRE-CHORUS': 'jazz_ska', 'CHORUS': 'jazz_ska', 'BRIDGE': 'jazz_ska', 'SOLO': 'jazz_ska', 'OUTRO': 'jazz_ska'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Flute', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'jazz_fill'},
    'samba': {'tempo_range': (150, 200), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'latin_percussion', 'melody': 'latin_rhythmic', 'bass': 'salsa_tumbao', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Steel Drums', 'harmony': 'Flute', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'latin_fill'},
    'tango': {'tempo_range': (100, 140), 'ts': (2, 4), 'scale': 'minor_harmonic', 'drum': 'none', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Violin', 'harmony': 'Accordion', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'default_fill'}, # Perlu ts (2,4)
    'mariachi': {'tempo_range': (120, 180), 'ts': (3, 4), 'scale': 'major', 'drum': 'latin_percussion', 'melody': 'ornate', 'bass': 'walking', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Trumpet', 'harmony': 'Nylon String Guitar', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'latin_fill'}, # Perlu ts (3,4)
    'bachata': {'tempo_range': (120, 140), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'latin_percussion', 'melody': 'latin_rhythmic', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Steel String Guitar', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'latin_fill'},
    'merengue': {'tempo_range': (120, 140), 'ts': (2, 4), 'scale': 'ionian', 'drum': 'latin_percussion', 'melody': 'latin_rhythmic', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Accordion', 'harmony': 'Trumpet', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'latin_fill'}, # Perlu ts (2,4)

    'reggae': {'tempo_range': (60, 100), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'reggae', 'melody': 'catchy', 'bass': 'reggae_skank', 'progression': {'INTRO': 'reggae_progression', 'VERSE': 'reggae_progression', 'PRE-CHORUS': 'reggae_progression', 'CHORUS': 'reggae_progression', 'BRIDGE': 'reggae_progression', 'SOLO': 'reggae_progression', 'OUTRO': 'reggae_progression'}, 'instruments': {'melody': 'Clean Electric Guitar', 'harmony': 'Drawbar Organ', 'bass': 'Electric Bass pick'}, 'melody_fx_config': {'DELAY': 60}, 'fill_in_style': 'default_fill'},
    'dancehall': {'tempo_range': (90, 110), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'electronic', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Synth Bass 2', 'harmony': 'Square Wave', 'bass': 'Synth Bass 2'}, 'fill_in_style': 'electronic_fill'},
    'dub': {'tempo_range': (60, 80), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'reggae', 'melody': 'ambient_pad', 'bass': 'reggae_skank', 'progression': {'INTRO': 'reggae_progression', 'VERSE': 'reggae_progression', 'PRE-CHORUS': 'reggae_progression', 'CHORUS': 'reggae_progression', 'BRIDGE': 'reggae_progression', 'SOLO': 'reggae_progression', 'OUTRO': 'reggae_progression'}, 'instruments': {'melody': 'Synth Bass 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'melody_fx_config': {'DELAY': 100, 'REVERB': 100, 'PHASER': 50}, 'fill_in_style': 'default_fill'},
    'calypso': {'tempo_range': (110, 140), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'latin_percussion', 'melody': 'latin_rhythmic', 'bass': 'walking', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Steel Drums', 'harmony': 'Flute', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'latin_fill'},
    'soca': {'tempo_range': (120, 150), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'latin_percussion', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Steel Drums', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'latin_fill'},

    # --- Musik Dunia (World Music) ---
    'afrobeat': {'tempo_range': (110, 130), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'tribal', 'melody': 'latin_rhythmic', 'bass': 'driving', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Tenor Sax', 'harmony': 'Drawbar Organ', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'tribal_fill'},
    'afrobeats': {'tempo_range': (100, 120), 'ts': (4, 4), 'scale': 'major', 'drum': 'electronic', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'electronic_fill'},
    'highlife': {'tempo_range': (110, 130), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'tribal', 'melody': 'latin_rhythmic', 'bass': 'walking', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Clean Electric Guitar', 'harmony': 'Trumpet', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'tribal_fill'},
    # 'juju', 'mbalax', 'kwaito', 'amapiano', 'gnawa', 'ethio_jazz' dapat ditambahkan di sini
    
    'k_pop': {'tempo_range': (100, 130), 'ts': (4, 4), 'scale': 'major', 'drum': 'pop', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'kpop_progression', 'VERSE': 'kpop_progression', 'PRE-CHORUS': 'kpop_progression', 'CHORUS': 'kpop_progression', 'BRIDGE': 'kpop_progression', 'SOLO': 'kpop_progression', 'OUTRO': 'kpop_progression'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},
    'j_pop': {'tempo_range': (110, 140), 'ts': (4, 4), 'scale': 'major', 'drum': 'pop', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},
    'c_pop': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'pentatonic_major', 'drum': 'pop', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},
    'japanese_traditional': {'tempo_range': (60, 100), 'ts': (4, 4), 'scale': 'hirajoshi_japanese', 'drum': 'none', 'melody': 'eastern_ornate', 'bass': 'none', 'progression': {'INTRO': 'pentatonic_minor', 'VERSE': 'pentatonic_minor', 'PRE-CHORUS': 'pentatonic_minor', 'CHORUS': 'pentatonic_minor', 'BRIDGE': 'pentatonic_minor', 'SOLO': 'pentatonic_minor', 'OUTRO': 'pentatonic_minor'}, 'instruments': {'melody': 'Shamisen', 'harmony': 'Ocarina', 'rhythm': 'none', 'bass': 'none'}, 'fill_in_style': 'default_fill'}, # Perlu 'none' untuk drum/bass
    'enka': {'tempo_range': (80, 120), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Violin', 'harmony': 'Accordion', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'default_fill'},
    
    'bollywood': {'tempo_range': (100, 140), 'ts': (4, 4), 'scale': 'phrygian_dominant', 'drum': 'tribal', 'melody': 'eastern_ornate', 'bass': 'driving', 'progression': {'INTRO': 'world_maqam_progression', 'VERSE': 'world_maqam_progression', 'PRE-CHORUS': 'world_maqam_progression', 'CHORUS': 'world_maqam_progression', 'BRIDGE': 'world_maqam_progression', 'SOLO': 'world_maqam_progression', 'OUTRO': 'world_maqam_progression'}, 'instruments': {'melody': 'Sitar', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'tribal_fill'},
    'bhangra': {'tempo_range': (130, 150), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'tribal', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'major_uptempo', 'VERSE': 'major_uptempo', 'PRE-CHORUS': 'major_uptempo', 'CHORUS': 'major_uptempo', 'BRIDGE': 'major_uptempo', 'SOLO': 'major_uptempo', 'OUTRO': 'major_uptempo'}, 'instruments': {'melody': 'Accordion', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'tribal_fill'},
    'classical_hindustani': {'tempo_range': (60, 120), 'ts': (4, 4), 'scale': 'maqam_hijaz_arabic', 'drum': 'none', 'melody': 'eastern_ornate', 'bass': 'none', 'progression': {'INTRO': 'world_maqam_progression', 'VERSE': 'world_maqam_progression', 'PRE-CHORUS': 'world_maqam_progression', 'CHORUS': 'world_maqam_progression', 'BRIDGE': 'world_maqam_progression', 'SOLO': 'world_maqam_progression', 'OUTRO': 'world_maqam_progression'}, 'instruments': {'melody': 'Sitar', 'harmony': 'Violin', 'rhythm': 'none', 'bass': 'none'}, 'fill_in_style': 'default_fill'}, # Perlu 'none'
    'classical_carnatic': {'tempo_range': (60, 120), 'ts': (4, 4), 'scale': 'maqam_hijaz_arabic', 'drum': 'none', 'melody': 'eastern_ornate', 'bass': 'none', 'progression': {'INTRO': 'world_maqam_progression', 'VERSE': 'world_maqam_progression', 'PRE-CHORUS': 'world_maqam_progression', 'CHORUS': 'world_maqam_progression', 'BRIDGE': 'world_maqam_progression', 'SOLO': 'world_maqam_progression', 'OUTRO': 'world_maqam_progression'}, 'instruments': {'melody': 'Violin', 'harmony': 'Sitar', 'rhythm': 'none', 'bass': 'none'}, 'fill_in_style': 'default_fill'}, # Perlu 'none'
    'qawwali': {'tempo_range': (100, 160), 'ts': (4, 4), 'scale': 'phrygian_dominant', 'drum': 'tribal', 'melody': 'eastern_ornate', 'bass': 'simple', 'progression': {'INTRO': 'world_maqam_progression', 'VERSE': 'world_maqam_progression', 'PRE-CHORUS': 'world_maqam_progression', 'CHORUS': 'world_maqam_progression', 'BRIDGE': 'world_maqam_progression', 'SOLO': 'world_maqam_progression', 'OUTRO': 'world_maqam_progression'}, 'instruments': {'melody': 'Accordion', 'harmony': 'Choir Aahs', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'tribal_fill'},

    'gamelan': {'tempo_range': (60, 120), 'ts': (4, 4), 'scale': 'slendro_indonesian', 'drum': 'none', 'melody': 'flowing', 'bass': 'none', 'progression': {'INTRO': 'pentatonic_major', 'VERSE': 'pentatonic_major', 'PRE-CHORUS': 'pentatonic_major', 'CHORUS': 'pentatonic_major', 'BRIDGE': 'pentatonic_major', 'SOLO': 'pentatonic_major', 'OUTRO': 'pentatonic_major'}, 'instruments': {'melody': 'Glockenspiel', 'harmony': 'Woodblock', 'rhythm': 'Woodblock', 'bass': 'none'}, 'fill_in_style': 'default_fill'},
    'kroncong': {'tempo_range': (70, 100), 'ts': (4, 4), 'scale': 'minor_natural', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Nylon String Guitar', 'harmony': 'Violin', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'default_fill'},
    'pop_sunda': {'tempo_range': (80, 120), 'ts': (4, 4), 'scale': 'pelog_indonesian', 'drum': 'standard', 'melody': 'ornate', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Accordion', 'harmony': 'Nylon String Guitar', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'default_fill'},

    'arabic_pop': {'tempo_range': (100, 130), 'ts': (4, 4), 'scale': 'phrygian_dominant', 'drum': 'tribal', 'melody': 'eastern_ornate', 'bass': 'driving', 'progression': {'INTRO': 'world_maqam_progression', 'VERSE': 'world_maqam_progression', 'PRE-CHORUS': 'world_maqam_progression', 'CHORUS': 'world_maqam_progression', 'BRIDGE': 'world_maqam_progression', 'SOLO': 'world_maqam_progression', 'OUTRO': 'world_maqam_progression'}, 'instruments': {'melody': 'Sitar', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'tribal_fill'},
    'arabic_classical': {'tempo_range': (60, 120), 'ts': (4, 4), 'scale': 'maqam_hijaz_arabic', 'drum': 'none', 'melody': 'eastern_ornate', 'bass': 'none', 'progression': {'INTRO': 'world_maqam_progression', 'VERSE': 'world_maqam_progression', 'PRE-CHORUS': 'world_maqam_progression', 'CHORUS': 'world_maqam_progression', 'BRIDGE': 'world_maqam_progression', 'SOLO': 'world_maqam_progression', 'OUTRO': 'world_maqam_progression'}, 'instruments': {'melody': 'Sitar', 'harmony': 'Violin', 'rhythm': 'none', 'bass': 'none'}, 'fill_in_style': 'default_fill'},
    'rai': {'tempo_range': (90, 120), 'ts': (4, 4), 'scale': 'phrygian_dominant', 'drum': 'tribal', 'melody': 'energetic', 'bass': 'driving', 'progression': {'INTRO': 'world_maqam_progression', 'VERSE': 'world_maqam_progression', 'PRE-CHORUS': 'world_maqam_progression', 'CHORUS': 'world_maqam_progression', 'BRIDGE': 'world_maqam_progression', 'SOLO': 'world_maqam_progression', 'OUTRO': 'world_maqam_progression'}, 'instruments': {'melody': 'Accordion', 'harmony': 'Synth Bass 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'tribal_fill'},
    # 'celtic', 'flamenco', 'fado', 'polka', 'balkan_brass' dapat ditambahkan di sini
    
    # --- Musik Klasik (Art Music Barat) ---
    'medieval': {'tempo_range': (60, 90), 'ts': (4, 4), 'scale': 'dorian', 'drum': 'none', 'melody': 'flowing', 'bass': 'none', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Flute', 'harmony': 'Violin', 'bass': 'Cello'}, 'fill_in_style': 'default_fill'},
    'renaissance': {'tempo_range': (80, 110), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'none', 'melody': 'flowing', 'bass': 'none', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Flute', 'harmony': 'Nylon String Guitar', 'bass': 'Cello'}, 'fill_in_style': 'default_fill'},
    'baroque': {'tempo_range': (100, 160), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'none', 'melody': 'energetic', 'bass': 'walking', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Violin', 'harmony': 'Cello', 'bass': 'Cello'}, 'fill_in_style': 'default_fill'},
    'classical_period': {'tempo_range': (100, 150), 'ts': (4, 4), 'scale': 'major', 'drum': 'none', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Violin', 'harmony': 'Acoustic Grand Piano', 'bass': 'Cello'}, 'fill_in_style': 'default_fill'},
    'romantic': {'tempo_range': (70, 120), 'ts': (4, 4), 'scale': 'minor_melodic', 'drum': 'none', 'melody': 'powerful', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Violin', 'harmony': 'Orchestral Strings', 'bass': 'Cello'}, 'fill_in_style': 'default_fill'},
    'modern_classical': {'tempo_range': (60, 180), 'ts': (4, 4), 'scale': 'chromatic', 'drum': 'none', 'melody': 'experimental', 'bass': 'none', 'progression': {'INTRO': 'chromatic_progression', 'VERSE': 'chromatic_progression', 'PRE-CHORUS': 'chromatic_progression', 'CHORUS': 'chromatic_progression', 'BRIDGE': 'chromatic_progression', 'SOLO': 'chromatic_progression', 'OUTRO': 'chromatic_progression'}, 'instruments': {'melody': 'Violin', 'harmony': 'Synth Strings 1', 'bass': 'Cello'}, 'fill_in_style': 'default_fill'},
    'contemporary_classical': {'tempo_range': (40, 200), 'ts': (4, 4), 'scale': 'chromatic', 'drum': 'none', 'melody': 'experimental', 'bass': 'none', 'progression': {'INTRO': 'chromatic_progression', 'VERSE': 'chromatic_progression', 'PRE-CHORUS': 'chromatic_progression', 'CHORUS': 'chromatic_progression', 'BRIDGE': 'chromatic_progression', 'SOLO': 'chromatic_progression', 'OUTRO': 'chromatic_progression'}, 'instruments': {'melody': 'Synth Strings 1', 'harmony': 'Polysynth Pad', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'default_fill'},
    'minimalism': {'tempo_range': (60, 120), 'ts': (4, 4), 'scale': 'ionian', 'drum': 'none', 'melody': 'simple', 'bass': 'none', 'progression': {'INTRO': 'ambient_pad_progression', 'VERSE': 'ambient_pad_progression', 'PRE-CHORUS': 'ambient_pad_progression', 'CHORUS': 'ambient_pad_progression', 'BRIDGE': 'ambient_pad_progression', 'SOLO': 'ambient_pad_progression', 'OUTRO': 'ambient_pad_progression'}, 'instruments': {'melody': 'Polysynth Pad', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'default_fill'},

    # --- Genre Fungsional & Niche Lainnya ---
    'epic_orchestral': {'tempo_range': (80, 120), 'ts': (4, 4), 'scale': 'minor_harmonic', 'drum': 'epic_orchestral', 'melody': 'powerful', 'bass': 'driving', 'progression': {'INTRO': 'epic_orchestral_progression', 'VERSE': 'epic_orchestral_progression', 'PRE-CHORUS': 'epic_orchestral_progression', 'CHORUS': 'epic_orchestral_progression', 'BRIDGE': 'epic_orchestral_progression', 'SOLO': 'epic_orchestral_progression', 'OUTRO': 'epic_orchestral_progression'}, 'instruments': {'melody': 'Orchestral Strings', 'harmony': 'Choir Aahs', 'bass': 'Synth Bass 2'}, 'ending': {'type': 'RITARDANDO_STOP', 'duration_bars': 4}, 'fill_in_style': 'default_fill'},
    'musical_theatre': {'tempo_range': (90, 140), 'ts': (4, 4), 'scale': 'major', 'drum': 'standard', 'melody': 'flowing', 'bass': 'walking', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Acoustic Grand Piano', 'harmony': 'Orchestral Strings', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    
    'gospel': {'tempo_range': (100, 140), 'ts': (4, 4), 'scale': 'mixolydian', 'drum': 'standard', 'melody': 'energetic', 'bass': 'walking', 'progression': {'INTRO': 'blues_12_bar', 'VERSE': 'blues_12_bar', 'PRE-CHORUS': 'blues_12_bar', 'CHORUS': 'blues_12_bar', 'BRIDGE': 'blues_12_bar', 'SOLO': 'blues_12_bar', 'OUTRO': 'blues_12_bar'}, 'instruments': {'melody': 'Drawbar Organ', 'harmony': 'Choir Aahs', 'bass': 'Electric Bass pick'}, 'fill_in_style': 'standard_fill'},
    'ccm': {'tempo_range': (100, 130), 'ts': (4, 4), 'scale': 'major', 'drum': 'pop', 'melody': 'catchy', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Steel String Guitar', 'harmony': 'String Ensemble 1', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
    'gregorian_chant': {'tempo_range': (40, 60), 'ts': (4, 4), 'scale': 'phrygian', 'drum': 'none', 'melody': 'flowing', 'bass': 'none', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Choir Aahs', 'harmony': 'none', 'rhythm': 'none', 'bass': 'none'}, 'fill_in_style': 'default_fill'}, # Perlu 'none'
    'worship': {'tempo_range': (60, 100), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'standard', 'melody': 'powerful', 'bass': 'simple', 'progression': {'INTRO': 'major_rich', 'VERSE': 'major_rich', 'PRE-CHORUS': 'major_rich', 'CHORUS': 'major_rich', 'BRIDGE': 'major_rich', 'SOLO': 'major_rich', 'OUTRO': 'major_rich'}, 'instruments': {'melody': 'Polysynth Pad', 'harmony': 'String Ensemble 1', 'bass': 'Synth Bass 1'}, 'fill_in_style': 'standard_fill'},

    'new_age': {'tempo_range': (60, 100), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'none', 'melody': 'ambient_pad', 'bass': 'simple', 'progression': {'INTRO': 'ambient_pad_progression', 'VERSE': 'ambient_pad_progression', 'PRE-CHORUS': 'ambient_pad_progression', 'CHORUS': 'ambient_pad_progression', 'BRIDGE': 'ambient_pad_progression', 'SOLO': 'ambient_pad_progression', 'OUTRO': 'ambient_pad_progression'}, 'instruments': {'melody': 'New Age Pad', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'melody_fx_config': {'REVERB': 100, 'CHORUS': 70}, 'fill_in_style': 'default_fill'},
    'experimental_avant_garde': {'tempo_range': (40, 200), 'ts': (random.choice([4,3,5]), random.choice([4,4,4])), 'scale': 'chromatic', 'drum': 'none', 'melody': 'experimental', 'bass': 'experimental', 'progression': {'INTRO': 'chromatic_progression', 'VERSE': 'chromatic_progression', 'PRE-CHORUS': 'chromatic_progression', 'CHORUS': 'chromatic_progression', 'BRIDGE': 'chromatic_progression', 'SOLO': 'chromatic_progression', 'OUTRO': 'chromatic_progression'}, 'instruments': {'melody': 'Synth Bass 2', 'harmony': 'Square Wave', 'rhythm': 'none', 'bass': 'none'}, 'melody_fx_config': {'REVERB': 100, 'DELAY': 100, 'PHASER': 100}, 'fill_in_style': 'electronic_fill'}, # Perlu drum 'none' dan ts acak
    'vaporwave': {'tempo_range': (60, 90), 'ts': (4, 4), 'scale': 'lydian', 'drum': 'electronic', 'melody': 'ambient_pad', 'bass': 'simple', 'progression': {'INTRO': 'ambient_pad_progression', 'VERSE': 'ambient_pad_progression', 'PRE-CHORUS': 'ambient_pad_progression', 'CHORUS': 'ambient_pad_progression', 'BRIDGE': 'ambient_pad_progression', 'SOLO': 'ambient_pad_progression', 'OUTRO': 'ambient_pad_progression'}, 'instruments': {'melody': 'Polysynth Pad', 'harmony': 'Synth Strings 1', 'bass': 'Synth Bass 1'}, 'melody_fx_config': {'CHORUS': 90, 'DELAY': 80}, 'fill_in_style': 'electronic_fill'},
    'lo_fi': {'tempo_range': (70, 90), 'ts': (4, 4), 'scale': 'pentatonic_minor', 'drum': 'standard', 'melody': 'flowing', 'bass': 'simple', 'progression': {'INTRO': 'minor_rich', 'VERSE': 'minor_rich', 'PRE-CHORUS': 'minor_rich', 'CHORUS': 'minor_rich', 'BRIDGE': 'minor_rich', 'SOLO': 'minor_rich', 'OUTRO': 'minor_rich'}, 'instruments': {'melody': 'Acoustic Grand Piano', 'harmony': 'Nylon String Guitar', 'bass': 'Acoustic Bass'}, 'fill_in_style': 'standard_fill'},
}

ALL_GENRES = sorted(list(GENRE_CONFIGS.keys()))

# --- FUNGSI HELPER GLOBAL ---

def get_midi_pitch(note_name):
    """Mengubah nama nada (misal: C4, Am) menjadi nilai MIDI pitch.
    Default octave adalah 4.
    """
    if not isinstance(note_name, str): return 60
    notes = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}
    octave = 4  # Default octave for general instruments

    note_name = note_name.upper()
    if note_name and note_name[-1].isdigit():
        octave = int(note_name[-1])
        note_part = note_name[:-1]
    else:
        note_part = note_name

    # Membersihkan suffix chord untuk mendapatkan hanya root note
    suffixes = ['M', 'MAJ', 'SUS', 'DIM', 'AUG', '7', '9', '11', '13', 'ADD', '5', '/']
    root_only = note_part
    
    if '/' in root_only: root_only = root_only.split('/')[0]

    for suffix in suffixes:
        if root_only.endswith(suffix):
            root_only = root_only[:-len(suffix)]
            break
            
    final_root = root_only
    
    if len(final_root) > 1 and final_root[1] in ('#', 'B'): final_root = final_root[:2]
    elif len(final_root) > 1: final_root = final_root[:1] 

    if final_root in notes:
        return notes[final_root] + (octave + 1) * 12
    
    return 60 # Default to C4 if not found

def chord_to_notes(chord_name, root_octave=5):
    """Mengubah nama chord menjadi daftar nilai MIDI pitch."""
    if not isinstance(chord_name, str): return [60]

    if '/' in chord_name: chord_name = chord_name.split('/')[0]

    root_name = chord_name[0]
    if len(chord_name) > 1 and chord_name[1] in ('#', 'b', 'B'):
        root_name += chord_name[1]
    
    root_pitch = get_midi_pitch(root_name + str(root_octave))
    
    major_triad = [0, 4, 7]
    minor_triad = [0, 3, 7]
    intervals = []
    
    is_minor = 'm' in chord_name and not 'maj' in chord_name and not 'M' in chord_name
    
    if '5' in chord_name or chord_name.endswith('5'): intervals.extend([0, 7])
    elif is_minor: intervals.extend(minor_triad)
    else: intervals.extend(major_triad)

    if '7' in chord_name:
        if 'maj7' in chord_name or 'M7' in chord_name: intervals.append(11) 
        elif 'dim7' in chord_name: intervals.append(9) 
        else: intervals.append(10) 
    
    if '9' in chord_name: intervals.append(14)
            
    notes = list(set([root_pitch + interval for interval in intervals]))
    
    # Octave correction for better range
    notes = [n - 12 if n > 80 else n for n in notes]
    notes = [n + 12 if n < 50 else n for n in notes]
        
    return notes

# MODIFIKASI: Fungsi untuk memecah lirik menjadi "suku kata" (untuk percobaan ini, ini adalah kata-kata)
def simple_syllabify(text):
    # Untuk percobaan awal, kita pecah per kata saja.
    # Pemrosesan suku kata sejati memerlukan pustaka NLP yang lebih canggih.
    words = re.findall(r'\b\w+\b', text.lower())
    return [word for word in words if word] # filter kata kosong

# --- FIXED REALISTIC MELODY GENERATOR ---
class RealisticMelodyGenerator:
    """Class untuk menghasilkan melodi yang lebih realistis."""
    # MODIFIKASI: Tambahkan parameter tempo dan ts untuk penyesuaian note_density
    def __init__(self, scale_notes, order=2, tempo=120, time_signature=(4,4)):
        self.scale_notes = scale_notes
        self.order = order
        self.tempo = tempo # MODIFIKASI
        self.ts_numerator = time_signature[0] # MODIFIKASI
        self.ts_denominator = time_signature[1] # MODIFIKASI
        self.transition_matrix = self._build_realistic_transition_matrix(scale_notes)
        
    def _build_realistic_transition_matrix(self, notes):
        """Membangun matrix transisi yang lebih natural dan musikal.
        MODIFIKASI: Memperkuat stepwise motion dan membatasi leap untuk harmonis.
        """
        matrix = {}
        
        # Extended scale notes (2 octaves untuk variasi)
        extended_notes = notes + [n + 12 for n in notes] + [n - 12 for n in notes]
        extended_notes = sorted(list(set([n for n in extended_notes if 48 <= n <= 84]))) # Range wajar
        
        for note in extended_notes:
            possible_next_notes = []
            
            # Probabilitas tinggi untuk stepwise motion (naik/turun 1-2 steps) - diperkuat
            for step in [-2, -1, 1, 2]:
                target_note = note + step
                if target_note in extended_notes: # Pastikan target_note ada di skala
                    possible_next_notes.extend([target_note] * 5) # Sangat prioritaskan stepwise
            
            # Probabilitas sedang untuk repetisi - diperkuat
            possible_next_notes.extend([note] * 3)
            
            # Probabilitas rendah untuk leap motion (lompatan 3-7 steps)
            # MODIFIKASI: Hanya izinkan lompatan konsonan
            consonant_intervals = [-12, -7, -5, -4, -3, 3, 4, 5, 7, 12] # Oktaf, 5th, 4th, 3th
            for interval in consonant_intervals:
                target_note = note + interval
                if target_note in extended_notes:
                    possible_next_notes.append(target_note) # Hanya 1 bobot

            # Sering kembali ke root note untuk rasa home
            root_note_in_range = next((n for n in extended_notes if (n % 12) == (self.scale_notes[0] % 12)), None)
            if root_note_in_range:
                possible_next_notes.extend([root_note_in_range] * 4) # Prioritaskan root

            # Filter untuk range yang wajar - sudah dilakukan di extended_notes
            matrix[note] = possible_next_notes
            
        return matrix

    # MODIFIKASI: Tambahkan current_chord_notes untuk harmonisasi
    def get_next_note(self, current_note, previous_note=None, current_chord_notes=None):
        """Pilih nada berikutnya dengan konteks arah melodi dan harmonisasi akor."""
        next_notes_pool = self.transition_matrix.get(current_note, self.scale_notes)
        
        weighted_notes = []
        chord_pitches_midi = []
        if current_chord_notes:
            chord_pitches_midi = [n % 12 for n in current_chord_notes]
        
        root_scale_midi = self.scale_notes[0] % 12
        
        for note in next_notes_pool:
            weight = 1
            
            # MODIFIKASI: Prioritaskan nada akor
            if (note % 12) in chord_pitches_midi:
                weight *= 5 # Sangat prioritaskan nada akor
            
            # MODIFIKASI: Prioritaskan nada root skala
            if (note % 12) == root_scale_midi:
                weight *= 3
            
            # Beri bobot berdasarkan arah melodi sebelumnya
            if previous_note:
                current_direction = current_note - previous_note
                new_direction = note - current_note
                
                # Beri bobot lebih untuk arah yang sama (melodic contour)
                if (current_direction > 0 and new_direction > 0) or \
                   (current_direction < 0 and new_direction < 0):
                    weight *= 2
                # Beri bobot lebih untuk perubahan arah yang natural (misal, lompatan kecil setelah step)
                elif abs(current_direction) > 3 and abs(new_direction) <= 2:
                    weight *= 1.5
                    
            # Tambahkan note sesuai weight
            for _ in range(int(weight)):
                weighted_notes.append(note)
        
        # Fallback jika tidak ada nada yang diweight (sangat jarang)
        if not weighted_notes:
            return random.choice(self.scale_notes)
        
        return random.choice(weighted_notes)

    # MODIFIKASI: Tambahkan `current_chord_notes` dan `lyrics_words_this_bar`
    def generate_notes_for_bar(self, time_start, root_pitch, style_config, current_chord_notes, lyrics_words_this_bar=None):
        """Menghasilkan melodi realistis untuk satu bar."""
        
        complexity = style_config.get('complexity', 'medium')
        note_density_config = style_config.get('note_density', 'medium')
        
        # MODIFIKASI: Penyesuaian dinamis note_density berdasarkan tempo
        # Jika tempo sangat lambat, paksa density lebih rendah (nada lebih panjang)
        if self.tempo < 80:
            actual_note_density = 'low'
        elif self.tempo < 100:
            if note_density_config == 'high': actual_note_density = 'medium'
            else: actual_note_density = note_density_config
        elif self.tempo > 160:
            if note_density_config == 'low': actual_note_density = 'medium'
            else: actual_note_density = note_density_config
        else:
            actual_note_density = note_density_config


        # Mapping density ke subdivisi yang lebih musikal
        subdivision_map = {
            'low': 1.0,      # Whole notes
            'medium': 0.5,   # Half notes  
            'high': 0.25,    # Quarter notes
            'very_high': 0.125, # 8th notes
            'extreme': 0.0625   # 16th notes
        }
        base_subdivision = subdivision_map.get(actual_note_density, 0.5)
        
        bar_length = (4.0 * self.ts_numerator) / self.ts_denominator
        
        melody_data = []
        
        # Extended scale untuk variasi oktaf
        extended_scale = self.scale_notes + [n + 12 for n in self.scale_notes] + [n - 12 for n in self.scale_notes]
        extended_scale = sorted(list(set([n for n in extended_scale if 48 <= n <= 84]))) # Filter range
        
        # MODIFIKASI: Logika untuk lirik per kata (syllabic_simple)
        if style_config.get('pattern_type') == 'syllabic':
            if lyrics_words_this_bar and len(lyrics_words_this_bar) > 0:
                notes_per_word = 1 # 1 nada per kata
                num_notes = len(lyrics_words_this_bar)
                # Alokasikan durasi secara merata untuk setiap kata dalam bar
                duration_per_note = bar_length / num_notes if num_notes > 0 else bar_length
                
                current_time_for_syllabic = time_start
                previous_pitch_syllabic = None
                current_pitch_syllabic = random.choice(extended_scale)
                
                for i in range(num_notes):
                    # Pilih nada yang harmonis dengan akor saat ini
                    next_pitch = self.get_next_note(current_pitch_syllabic, previous_pitch_syllabic, current_chord_notes)
                    previous_pitch_syllabic = current_pitch_syllabic
                    current_pitch_syllabic = next_pitch
                    
                    # Jaga range pitch
                    current_pitch_syllabic = max(48, min(84, current_pitch_syllabic))
                    
                    velocity = 90 + random.randint(-5, 5)
                    
                    melody_data.append((current_pitch_syllabic, current_time_for_syllabic, duration_per_note * 0.9, velocity, None))
                    current_time_for_syllabic += duration_per_note
                return melody_data
            else: # Jika tidak ada lirik tapi style syllabic, fallback ke simple flowing melody
                style_config['pattern_type'] = 'legato'
                note_density_config = 'low' # Nada panjang
                actual_note_density = 'low'
                base_subdivision = subdivision_map.get(actual_note_density, 0.5)


        # Logika normal untuk generative melody
        num_steps = int(bar_length / base_subdivision)
        
        current_time = time_start
        
        current_pitch = random.choice(extended_scale)
        previous_pitch = current_pitch
        
        # SPECIAL STYLES - Tetap pertahankan untuk genre khusus
        if style_config.get('pattern_type') == 'sweep_arp':
            return self._generate_sweep_arpeggio(time_start, root_pitch, bar_length)
        elif style_config.get('pattern_type') == 'random': # Untuk experimental
            return self._generate_experimental_melody(time_start, bar_length)
        
        # REALISTIC MELODY GENERATION (umum)
        for step in range(num_steps):
            # Variasi durasi untuk feel lebih natural
            duration_variation = random.uniform(0.8, 1.2)
            duration = base_subdivision * 0.9 * duration_variation
            
            # Pilih nada berikutnya
            # MODIFIKASI: Gunakan current_chord_notes dalam pemilihan nada
            next_pitch = self.get_next_note(current_pitch, previous_pitch, current_chord_notes)
            previous_pitch = current_pitch
            current_pitch = next_pitch
            
            # Jaga range pitch
            current_pitch = max(48, min(84, current_pitch))
            
            # Tambahkan rest untuk breath yang natural (kurangi jika density tinggi/syllabic)
            if complexity in ['medium', 'high'] and random.random() < 0.1 and style_config.get('pattern_type') != 'syllabic':
                duration = 0.0
            
            # Velocity dengan dynamic variation yang realistis
            base_velocity = 95
            # Beri accent pada beat strong
            beat_position = (step * base_subdivision) % self.ts_numerator # MODIFIKASI: gunakan ts_numerator
            if beat_position == 0:  # Beat 1 (paling kuat)
                velocity_variation = random.randint(10, 20)
            elif beat_position == (self.ts_numerator // 2 if self.ts_numerator > 2 else 0): # Beat 3 jika 4/4
                velocity_variation = random.randint(0, 10)
            else:  # Beat weak
                velocity_variation = random.randint(-10, 0)
            
            velocity = max(60, min(127, base_velocity + velocity_variation))
            
            if duration > 0.01:
                melody_data.append((current_pitch, current_time, duration, velocity, None))
            
            current_time += base_subdivision
            
        return melody_data

    def _generate_sweep_arpeggio(self_melody_gen, time_start, root_pitch, bar_length):
        """Generate fast sweep arpeggios untuk style neo-classical."""
        melody_data = []
        current_time = time_start
        
        # Arpeggio pattern yang lebih musikal
        arp_patterns = [
            [root_pitch, root_pitch + 4, root_pitch + 7, root_pitch + 12],  # Major arpeggio
            [root_pitch, root_pitch + 3, root_pitch + 7, root_pitch + 12],  # Minor arpeggio
            [root_pitch, root_pitch + 4, root_pitch + 7, root_pitch + 11, root_pitch + 14]  # Maj7 arpeggio
        ]
        
        pattern = random.choice(arp_patterns)
        note_duration = 0.125  # 32nd notes
        
        # Generate ascending-descending pattern
        full_pattern = pattern + pattern[-2:0:-1]  # Naik lalu turun
        num_notes = min(int(bar_length / note_duration), len(full_pattern) * 2)
        
        for i in range(num_notes):
            pitch = full_pattern[i % len(full_pattern)]
            # Variasi velocity untuk emphasis
            velocity = 105 + (5 if i % 4 == 0 else -5)
            
            melody_data.append((pitch, current_time, note_duration * 0.9, velocity, None))
            current_time += note_duration
        
        return melody_data

    def _generate_experimental_melody(self, time_start, bar_length):
        """Generate melodi eksperimental (dissonant/acak)."""
        melody_data = []
        current_time = time_start
        note_duration = random.choice([0.125, 0.25, 0.5])
        
        while current_time < time_start + bar_length:
            pitch = random.randint(40, 90) # Range pitch yang lebih luas
            velocity = random.randint(50, 100)
            melody_data.append((pitch, current_time, note_duration * 0.9, velocity, None))
            current_time += note_duration
            note_duration = random.choice([0.125, 0.25, 0.5]) # Variasi durasi
        return melody_data


# ========== FIXED REALISTIC MIDI CREATION CLASS ==========
class RealisticMIDICreator:
    def __init__(self, tempo, time_signature=(4, 4)):
        self.tempo = tempo
        self.ts_numerator = time_signature[0]
        self.ts_denominator = time_signature[1]
        self.midi = MIDIFile(5) 
        self.tracks = {}
        self.channel_map = {}
        self.instrument_map = {}
        self.next_channel = 0
        self.bar_length = (4.0 * self.ts_numerator) / self.ts_denominator 
    
    def _get_new_track_and_channel(self, name, instrument_name, is_drum=False):
        track_index = self.next_channel # Rename 'track' to 'track_index' to avoid confusion with the `NoteTrack` object later
        channel = 9 if is_drum else self.next_channel
        self.midi.addTrackName(track_index, 0, name)
        self.midi.addTempo(track_index, 0, self.tempo)
        self.midi.addTimeSignature(track_index, 0, self.ts_numerator, self.ts_denominator, 24, 8) 

        if not is_drum:
            program = INSTRUMENTS.get(instrument_name, 0)
            self.midi.addProgramChange(track_index, channel, 0, program)
            
            config = PANPOT_CONFIG.get(name.lower(), PANPOT_CONFIG.get('melody'))
            pan_value = 64 + int(config['pan'] * 63 / 100) 
            self.midi.addControllerEvent(track_index, channel, 0, 10, pan_value) 
            self.midi.addControllerEvent(track_index, channel, 0, 7, config['volume'])

        # Store the NoteTrack object, not just the index
        note_track_obj = self.NoteTrack(self.midi, track_index, channel, instrument_name, self.tracks)
        self.tracks[name] = note_track_obj # Store the instance of NoteTrack class
        self.channel_map[name] = channel
        self.instrument_map[name] = instrument_name
        self.next_channel += 1
        
        # Nested class definition (moved here to ensure 'self' is in scope for RealisticMIDICreator)
        # This was the original cause of the error: `self.tracks` stored integers (track indices)
        # but the code tried to call methods on them as if they were `NoteTrack` objects.
        # By storing `NoteTrack` objects directly, this is resolved.
        class NoteTrack:
            def __init__(self, midi, track_index, channel, instrument_name, tracks_dict): 
                self.midi = midi
                self.track_index = track_index
                self.channel = channel
                self.instrument_name = instrument_name
                self.tracks = tracks_dict 
            
            def addNote(self, pitch, time, duration, volume):
                self.midi.addNote(self.track_index, self.channel, pitch, time, duration, volume)
                
            def addController(self, time, controller_num, parameter):
                parameter = max(0, min(127, parameter))
                self.midi.addControllerEvent(self.track_index, self.channel, time, controller_num, parameter)
                
            def addPitchWheel(self, time, bend_value):
                final_bend = max(0, min(16383, bend_value + 8192))
                self.midi.addPitchWheelEvent(self.track_index, self.channel, time, final_bend)
        
        return note_track_obj # Return the created NoteTrack object

    def prepare_tracks(self, instruments):
        self.next_channel = 0 
        self.tracks = {} # Ensure self.tracks is re-initialized for each generation

        # Define NoteTrack as a nested class directly within RealisticMIDICreator
        # to ensure it's accessible when _get_new_track_and_channel is called.
        # This also ensures `self.tracks` correctly stores instances of `NoteTrack`.
        class NoteTrack:
            def __init__(self, midi, track_index, channel, instrument_name, tracks_dict): 
                self.midi = midi
                self.track_index = track_index
                self.channel = channel
                self.instrument_name = instrument_name
                self.tracks = tracks_dict 
            
            def addNote(self, pitch, time, duration, volume):
                self.midi.addNote(self.track_index, self.channel, pitch, time, duration, volume)
                
            def addController(self, time, controller_num, parameter):
                parameter = max(0, min(127, parameter))
                self.midi.addControllerEvent(self.track_index, self.channel, time, controller_num, parameter)
                
            def addPitchWheel(self, time, bend_value):
                final_bend = max(0, min(16383, bend_value + 8192))
                self.midi.addPitchWheelEvent(self.track_index, self.channel, time, final_bend)
        self.NoteTrack = NoteTrack # Make it accessible within the class

        # Periksa apakah instrumen ada sebelum membuat track
        # Ini akan membuat track None jika instrumen disetel ke 'none'
        if instruments.get('melody'):
            self.melody_track = self._get_new_track_and_channel('Melody', instruments['melody'])
        else: self.melody_track = None 

        if instruments.get('harmony'):
            self.harmony_track = self._get_new_track_and_channel('Harmony', instruments['harmony'])
        else: self.harmony_track = None

        if instruments.get('rhythm'):
            self.rhythm_track = self._get_new_track_and_channel('Rhythm', instruments['rhythm'])
        else: self.rhythm_track = None

        if instruments.get('bass'):
            self.bass_track = self._get_new_track_and_channel('Bass', instruments['bass'])
        else: self.bass_track = None

        # Track drum selalu dibuat, tetapi notes hanya ditambahkan jika drum_style bukan 'none'
        # drum_track harus selalu ada, bahkan jika 'percussion' is None
        self.drum_track = self._get_new_track_and_channel('Drums', instruments.get('percussion', 'Standard Kit'), is_drum=True)
        
    def apply_melody_effects(self, bar_index, current_time, melody_fx_config, current_section_name):
        """Terapkan efek yang lebih realistis dan subtle."""
        # Perbaiki: Cek jika self.melody_track adalah None
        if self.melody_track: 
            for fx_name, value in melody_fx_config.items():
                if fx_name in MIDI_CONTROLLERS and bar_index == 0:
                    controller_num = MIDI_CONTROLLERS[fx_name]
                    # Kurangi intensity efek untuk lebih natural
                    natural_value = int(value * 0.7)  # Reduce effect intensity
                    self.melody_track.addController(current_time, controller_num, natural_value)

            # Pitch bend yang lebih subtle
            pb_config = melody_fx_config.get('pitch_bend', {})
            if pb_config and pb_config.get('bar_index') == current_section_name:
                effect_type = pb_config.get('type')
                depth = pb_config.get('depth', 50) * 0.6  # Reduce depth for realism
                
                if effect_type in ['BEND', 'WAH']:
                    # Bend yang lebih halus dan musical
                    bend_times = [0.25, 0.5, 0.75, 0.9]
                    bend_values = [int(depth * 40), 0, int(-depth * 40), 0]  # Less extreme - FIX: convert to int
                    
                    for bend_time, bend_value in zip(bend_times, bend_values):
                        self.melody_track.addPitchWheel(
                            current_time + self.bar_length * bend_time, 
                            bend_value
                        )
                
                elif effect_type in ['VIBRATO', 'TREMOLO']:
                    # Modulation yang lebih subtle
                    self.melody_track.addController(current_time, MIDI_CONTROLLERS['MODULATION'], int(depth))
                    self.melody_track.addController(current_time + self.bar_length, MIDI_CONTROLLERS['MODULATION'], 0)

    def apply_ending(self, ending_config, total_bars):
        """Terapkan ending yang lebih natural."""
        ending_type = ending_config.get('type')
        duration_bars = ending_config.get('duration_bars', 4)
        
        start_bar = total_bars - duration_bars
        start_time = start_bar * self.bar_length
        end_time = total_bars * self.bar_length
        
        if start_bar < 0: start_bar = 0

        if ending_type == 'FADE_OUT' or ending_type == 'FILTER_FADE':
            # Fade out yang lebih gradual
            steps = 8
            for i in range(steps):
                fade_time = start_time + (end_time - start_time) * (i / steps)
                fade_volume = int(100 * (1 - (i / steps)))
                
                # Perbaiki: Iterasi melalui self.tracks (yang sekarang berisi objek NoteTrack)
                for name_key, track_obj in self.tracks.items():
                    if track_obj: # Hanya apply jika track ada (misal, jika instrumen disetel ke 'none')
                        channel = track_obj.channel # Ambil channel dari objek NoteTrack
                        self.midi.addControllerEvent(track_obj.track_index, channel, fade_time, 7, fade_volume)
            
        elif 'RITARDANDO' in ending_type:
            # Ritardando yang lebih natural
            steps = 10
            time_per_step = (end_time - start_time) / steps
            start_tempo = self.tempo
            end_tempo = max(40, start_tempo * 0.5)  # Jangan terlalu lambat

            current_time_step = start_time
            for i in range(steps):
                progress = i / steps
                # Curve easing untuk ritardando yang natural
                ease_factor = progress ** 1.5
                new_tempo = start_tempo + (end_tempo - start_tempo) * ease_factor
                self.midi.addTempo(0, current_time_step, new_tempo)
                current_time_step += time_per_step

    def add_harmony_notes(self, time, chord, density_factor=1.0):
        """Harmoni yang lebih kaya dan realistis."""
        if not self.harmony_track: return # Tambahan: Cek jika track harmony tidak ada
        chord_notes = chord_to_notes(chord, root_octave=5)
        
        # Tambahkan extended harmony
        if len(chord_notes) >= 3:
            # Add 9th atau extended notes untuk richness
            if random.random() < 0.3:
                chord_notes.append(chord_notes[0] + 14)  # 9th
            if random.random() < 0.2:
                chord_notes.append(chord_notes[0] + 17)  # 11th
        
        if density_factor >= 1.0:
            # Mainkan chord dengan arpeggiation subtle
            note_delay = 0.02  # Small delay antara notes untuk richness
            for i, note in enumerate(chord_notes):
                note_time = time + (i * note_delay)
                self.harmony_track.addNote(note, note_time, self.bar_length - 0.1, 75)
        else:
            # Mainkan chord di strong beats dengan variasi
            beat_duration = self.bar_length / self.ts_numerator
            play_beats = [0]  # Always play on beat 1
            
            if density_factor > 0.4 and self.ts_numerator >= 4:
                play_beats.append(2)  # Add beat 3
            
            for beat in play_beats:
                for note in chord_notes:
                    self.harmony_track.addNote(
                        note, 
                        time + beat * beat_duration + 0.05, 
                        beat_duration * 0.8, 
                        70 + random.randint(-5, 5)  # Velocity variation
                    )
    
    def add_rhythm_notes(self, time, chord, rhythm_style_config, bar_index):
        """Rhythm guitar yang lebih realistis dengan groove."""
        if not self.rhythm_track: return # Tambahan: Cek jika track rhythm tidak ada
        rhythm_notes = chord_to_notes(chord, root_octave=4)
        
        complexity = rhythm_style_config.get('complexity', 'medium')
        density = rhythm_style_config.get('density', 0.7)
        
        beat_duration = 1.0
        current_time = time
        
        for beat_num in range(self.ts_numerator):
            # Probabilitas main berdasarkan density
            if random.random() < density:
                # Pilih note dari chord (biasanya root atau fifth)
                if rhythm_notes:
                    note_pitch = random.choice([rhythm_notes[0], rhythm_notes[-1]])  # Root atau fifth
                    
                    # Durasi dengan variasi groove
                    duration_variation = random.uniform(0.7, 0.95)
                    duration = beat_duration * duration_variation
                    
                    # Velocity dengan accent natural
                    base_velocity = rhythm_style_config.get('velocity', 85)
                    if beat_num in [0, 2]:  # Strong beats
                        velocity = base_velocity + random.randint(0, 10)
                    else:  # Weak beats
                        velocity = base_velocity + random.randint(-10, 0)
                    
                    self.rhythm_track.addNote(note_pitch, current_time, duration, velocity)
            
            current_time += beat_duration
        
        return time + self.bar_length

    def add_bass_notes(self, time, chord, bass_style_config, kick_drum_pattern=None):
        """Bass line yang lebih groovy dan natural dengan volume yang ditingkatkan, diselaraskan dengan kick drum."""
        if not self.bass_track: return # Tambahan: Cek jika track bass tidak ada
        # Menurunkan bass 2 oktaf dari root chord yang dihitung oleh get_midi_pitch(chord)
        # get_midi_pitch(chord) mengembalikan note di oktaf 4 atau 5, jadi -24 akan menempatkannya di oktaf 2 atau 3
        bass_pitch = get_midi_pitch(chord) - 24 
        
        pattern = bass_style_config['pattern']
        velocity = bass_style_config['velocity']
        beat_duration = self.bar_length / self.ts_numerator
        current_time = time
        
        # Penanganan untuk bass style 'experimental'
        if bass_style_config.get('pattern') == ['root', 'b2', 'b5', '8va']:
            # Implementasi sederhana untuk experimental bass: acak dan disonan
            for i in range(self.ts_numerator):
                # Generasi nada di luar skala atau dengan interval yang tidak biasa
                note_to_play = bass_pitch + random.choice([0, 1, 6, 12, -1, -6]) 
                duration = random.uniform(0.2, 0.8) * beat_duration
                varied_velocity = random.randint(70, 110)
                self.bass_track.addNote(note_to_play, current_time, duration, varied_velocity)
                current_time += beat_duration
            return time + self.bar_length


        for i in range(self.ts_numerator):
            step = pattern[i % len(pattern)]
            
            note_to_play = bass_pitch
            duration = beat_duration * 0.9
            
            # Selaraskan ritme bass dengan kick drum
            kick_on_this_beat = False
            if kick_drum_pattern:
                for kick_beat, _, _ in kick_drum_pattern:
                    # Membandingkan posisi beat dengan toleransi kecil
                    if abs((beat_duration * i) - (beat_duration * kick_beat)) < 0.05: 
                        kick_on_this_beat = True
                        break

            if step == 'root': 
                note_to_play = bass_pitch
            elif step == 'third': 
                note_to_play = bass_pitch + (3 if 'm' in chord else 4)
            elif step == 'fifth': 
                note_to_play = bass_pitch + 7
            elif step == 'seventh': 
                note_to_play = bass_pitch + 10
            elif step == 'rest': 
                duration = 0.0
            
            # Tambahkan occasional slides/approach notes untuk realism
            if step != 'rest' and random.random() < 0.2:
                # Add grace note atau slide
                approach_note = note_to_play - 2
                self.bass_track.addNote(approach_note, current_time - 0.05, 0.05, velocity - 20)
            
            if duration > 0:
                varied_velocity = velocity + random.randint(-5, 8)  # Reduced negative variation, increased positive
                varied_velocity = min(127, varied_velocity)  # Ensure doesn't exceed max
                
                # Tambahkan emphasis pada bass jika bertepatan dengan kick drum
                if kick_on_this_beat:
                    varied_velocity = min(127, varied_velocity + 15) # Boost velocity saat kick
                    duration = beat_duration * 0.7 # Sedikit lebih pendek untuk punch
                elif i == 0:  # First beat
                    varied_velocity = min(127, varied_velocity + 5)
                
                self.bass_track.addNote(note_to_play, current_time, duration, varied_velocity)
            
            current_time += beat_duration
            
        return time + self.bar_length

    def add_drum_pattern(self, time, beats_per_bar, drum_style_name):
        """Drum pattern yang lebih humanized dan groovy."""
        patterns = {
            'standard': [
                (0, 'kick_drum', 110), (1, 'closed_hihat', 85), 
                (2, 'snare_drum', 115), (3, 'closed_hihat', 85)
            ],
            'dangdut': [
                (0, 'kick_drum', 115), (1, 'snare_drum', 120), 
                (2, 'kick_drum', 115), (3, 'snare_drum', 120), 
                (1.5, 'clap', 90), (0.75, 'cowbell', 80)
            ],
            'koplo': [
                (0, 'kick_drum', 120), (0.5, 'closed_hihat', 90), 
                (2, 'snare_drum', 125), (3, 'closed_hihat', 90), 
                (3.5, 'low_mid_tom', 110), (1.25, 'tambourine', 100)
            ],
            'rock': [
                (0, 'kick_drum', 115), (0.75, 'closed_hihat', 80), 
                (1, 'closed_hihat', 100), (2, 'snare_drum', 120), 
                (3, 'closed_hihat', 100), (3.5, 'kick_drum', 95),
                (1.5, 'crash_cymbal', 120)
            ],
            'metal': [
                (0, 'kick_drum', 125), (0.25, 'kick_drum', 125), 
                (1, 'closed_hihat', 100), (2, 'snare_drum', 120), 
                (3, 'closed_hihat', 100), (2.5, 'crash_cymbal', 120)
            ],
            'jazz': [
                (0, 'ride_cymbal', 100), (1, 'ride_cymbal', 100), 
                (2, 'snare_drum', 40), (2.5, 'snare_drum', 105), 
                (3, 'ride_cymbal', 100), (0.75, 'closed_hihat', 80),
                (1.75, 'kick_drum', 90)
            ],
            'electronic': [
                (0, 'kick_drum', 115), (0.5, 'closed_hihat', 90),
                (1, 'snare_drum', 100), (1.5, 'closed_hihat', 90),
                (2, 'kick_drum', 115), (2.5, 'closed_hihat', 90),
                (3, 'snare_drum', 105), (3.5, 'closed_hihat', 90),
            ],
            'pop': [
                (0, 'kick_drum', 105), (1, 'closed_hihat', 80),
                (2, 'snare_drum', 110), (3, 'closed_hihat', 80),
            ],
            'funk': [ 
                (0, 'kick_drum', 115), (0.5, 'closed_hihat', 90),
                (1, 'closed_hihat', 90), (1.5, 'closed_hihat', 90),
                (2, 'snare_drum', 120), (2.5, 'closed_hihat', 90),
                (3, 'closed_hihat', 90), (3.5, 'closed_hihat', 90),
            ],
            'latin_percussion': [ 
                (0, 'kick_drum', 100), (0.5, 'closed_hihat', 80),
                (1, 'snare_drum', 90), (1.5, 'open_hihat', 85),
                (2, 'kick_drum', 105), (2.5, 'closed_hihat', 80),
                (3, 'snare_drum', 95), (3.5, 'cowbell', 70),
            ],
            'tribal': [ 
                (0, 'kick_drum', 110), (0.75, 'low_tom', 90),
                (1.5, 'high_tom', 90), (2, 'kick_drum', 110),
                (2.75, 'mid_tom', 95), (3.5, 'low_tom', 90),
            ],
            'reggae': [ 
                (0, 'closed_hihat', 80), (1, 'closed_hihat', 80),
                (2, 'kick_drum', 110), (2, 'snare_drum', 115), # Kick and snare on beat 3
                (3, 'closed_hihat', 80), (3.5, 'open_hihat', 85),
            ],
            'epic_orchestral': [ 
                (0, 'kick_drum', 120), (1, 'low_tom', 100),
                (2, 'kick_drum', 120), (3, 'snare_drum', 110),
            ],
            'experimental': [ # Drum style for experimental, more sparse and dynamic
                (0, random.choice(['kick_drum', 'snare_drum', 'crash_cymbal']), random.randint(80, 120)),
                (random.uniform(0.5, 1.5), random.choice(['closed_hihat', 'open_hihat', 'ride_cymbal']), random.randint(60, 100)),
                (random.uniform(2.0, 3.0), random.choice(['kick_drum', 'snare_drum', 'low_tom']), random.randint(80, 120)),
            ],
            'none': [] # Jika drum_style adalah 'none', tidak ada pola
        }
        
        current_pattern = patterns.get(drum_style_name.lower(), patterns['standard'])
        
        # Jika drum_style adalah 'none', langsung return tanpa menambahkan notes
        if drum_style_name.lower() == 'none':
            return time + self.bar_length, []

        beat_duration = 1.0
        
        # Perbaiki: Cek jika self.drum_track adalah None
        if not self.drum_track:
            return time + self.bar_length, [] # Jika drum_track tidak ada, lewati penambahan notes drum

        for beat, drum_name, base_velocity in current_pattern:
            # Handle random ts for experimental
            if drum_style_name == 'experimental':
                if beat < beats_per_bar:
                    note_time = time + beat * beat_duration
                    velocity = random.randint(base_velocity - 20, base_velocity + 20)
                    pitch = DRUM_MAPPING.get(drum_name.lower(), 36)
                    self.drum_track.addNote(pitch, note_time, 0.1, max(40, min(127, velocity)))
            else: # Humanization untuk pola non-experimental
                if beat < beats_per_bar:
                    # Humanization: timing variation
                    time_variation = random.uniform(-0.02, 0.02)
                    note_time = time + beat * beat_duration + time_variation
                    
                    # Humanization: velocity variation
                    velocity_variation = random.randint(-8, 8)
                    velocity = max(40, min(127, base_velocity + velocity_variation))
                    
                    pitch = DRUM_MAPPING.get(drum_name.lower(), 36)
                    self.drum_track.addNote(pitch, note_time, 0.1, velocity)
        
        # Mengembalikan pola kick drum untuk penyelarasan bass
        kick_drum_only_pattern = [(b, d, v) for b, d, v in current_pattern if d == 'kick_drum']
        return time + self.bar_length, kick_drum_only_pattern

    def add_drum_fill_in(self, time, drum_style_name, bars_before_fill=1):
        """Menambahkan fill-in drum yang humanized di akhir sebuah section."""
        # Perbaiki: Cek jika self.drum_track adalah None
        if not self.drum_track:
            return time + self.bar_length # Jika drum_track tidak ada, tidak ada fill-in

        fill_pattern_name = GENRE_CONFIGS.get(drum_style_name, {}).get('fill_in_style', 'default_fill')
        fill_pattern = FILL_IN_DRUM_PATTERNS.get(fill_pattern_name, FILL_IN_DRUM_PATTERNS['default_fill'])
        
        # Durasi fill-in biasanya 1 bar atau 2 bar terakhir dari section
        # Asumsi fill-in adalah 1 bar penuh
        
        beat_duration = 1.0 # Dalam quarter notes
        
        for beat, drum_name, base_velocity in fill_pattern:
            # Humanization: timing variation
            time_variation = random.uniform(-0.03, 0.03)
            note_time = time + beat * beat_duration + time_variation
            
            # Humanization: velocity variation
            velocity_variation = random.randint(-10, 10)
            velocity = max(40, min(127, base_velocity + velocity_variation))
            
            pitch = DRUM_MAPPING.get(drum_name.lower(), 36)
            self.drum_track.addNote(pitch, note_time, 0.1, velocity) # Durasi pendek untuk drum
        
        return time + self.bar_length # Maju 1 bar setelah fill

    def save_midi(self, filename):
        with open(filename, "wb") as output_file:
            self.midi.writeFile(output_file)

# --- CORE LOGIC CLASS DENGAN REALISM ENHANCEMENT ---
class RealisticMusicGenerationEngine:
    def __init__(self):
        self.genre_configs = GENRE_CONFIGS
        self.instruments_map = DEFAULT_INSTRUMENTS 
        self.scales = ENHANCED_SCALES
        self.progressions = DYNAMIC_CHORD_PROGRESSIONS
        self.bass_styles = BASS_STYLES
        self.melody_styles = MELODY_STYLES
        self.rhythm_styles = RHYTHM_STYLES
        self.pos_keywords = POSITIVE_KEYWORDS
        self.neg_keywords = NEGATIVE_KEYWORDS
    
    def get_genre_details(self, genre, custom_tempo=None):
        config = self.genre_configs.get(genre, self.genre_configs['rock'])
        
        # Penanganan khusus untuk 'none' pada drum, bass, rhythm, harmony
        final_instruments = DEFAULT_INSTRUMENTS.copy()
        for role, default_inst in DEFAULT_INSTRUMENTS.items():
            if role in config.get('instruments', {}):
                if config['instruments'][role] == 'none':
                    final_instruments[role] = None # Set to None jika tidak ada instrumen
                else:
                    final_instruments[role] = config['instruments'][role]
            else:
                final_instruments[role] = default_inst

        # Jika drum_style adalah 'none', pastikan track percussion juga None
        drum_style = config.get('drum', 'standard')
        if drum_style == 'none':
            final_instruments['percussion'] = None
        
        tempo = custom_tempo
        if tempo is None or not (60 <= tempo <= 300):
            tempo_range = config.get('tempo_range', (120, 140))
            # Pilih tempo yang lebih musikal (kelipatan 5)
            tempo = random.choice(range(tempo_range[0], tempo_range[1] + 1, 5))
        
        # Handle random time signature for experimental
        time_signature = config.get('ts', (4, 4))
        if isinstance(time_signature, tuple) and len(time_signature) == 2 and callable(time_signature[0]):
             time_signature = (time_signature[0](), time_signature[1]()) # Panggil fungsi random.choice
        
        return {
            'instruments': final_instruments,
            'default_melody_style': config.get('melody', 'catchy'),
            'default_rhythm_style': config.get('rhythm', 'standard'),
            'tempo': tempo, 
            'time_signature': time_signature, # Menggunakan time_signature yang sudah dihandle random
            'scale_name': config.get('scale', 'minor'), 
            'bass_style': config.get('bass', 'driving'),
            'drum_style': config.get('drum', 'standard'),
            'chord_progression_key': config.get('progression', 'major_rich'), # Ini akan diubah menjadi dict
            'melody_fx_config': config.get('melody_fx_config', {}), 
            'ending_config': config.get('ending', {'type': 'FADE_OUT', 'duration_bars': 4}),
            'fill_in_style': config.get('fill_in_style', 'default_fill') # Tambahkan fill_in_style
        }

    def determine_dynamic_parameters(self, lyrics_theme, genre_details, key):
        """Analisis mood yang lebih nuanced untuk hasil yang lebih natural."""
        score = 0
        tokens = re.findall(r'\b\w+\b', lyrics_theme.lower())
        
        for token in tokens:
            if token in self.pos_keywords: score += 1
            if token in self.neg_keywords: score -= 1
        
        # Tonality yang lebih nuanced
        if score >= 2:
            tonality = 'major'
        elif score <= -2:
            tonality = 'minor'
        else:
            # Untuk score netral, gunakan genre default dengan variasi subtle
            genre_scale = genre_details['scale_name']
            if 'minor' in genre_scale:
                tonality = 'minor'
            else:
                tonality = 'major'
        
        key_note = key.strip().upper().replace('M', '')
        
        if tonality == 'minor' and 'M' not in key and 'm' not in key: 
            final_key = key_note + 'm' 
        elif tonality == 'major' and 'm' in key: 
            final_key = key_note.replace('m','')
        else: 
            final_key = key
        
        final_scale = genre_details['scale_name']

        tempo = genre_details['tempo']
        
        # Chord density yang lebih musical
        if tempo > 160:
            chord_density = 0.5  # Lebih cepat, lebih banyak chord changes
        elif tempo < 90:
            chord_density = 2.0  # Lebih lambat, lebih sedikit chord changes
        else:
            chord_density = 1.0  # Standard

        # *** PERUBAHAN UTAMA DI SINI ***
        # Mengambil progresi berdasarkan section
        chord_progression_map = genre_details['chord_progression_key']
        # Pastikan ini adalah dictionary, jika tidak, fallback ke satu progresi default
        if not isinstance(chord_progression_map, dict):
            chord_progression_map = {
                'INTRO': chord_progression_map, 'VERSE': chord_progression_map, 
                'PRE-CHORUS': chord_progression_map, 'CHORUS': chord_progression_map, 
                'BRIDGE': chord_progression_map, 'SOLO': chord_progression_map, 
                'OUTRO': chord_progression_map
            }

        section_chord_pools = {}
        for section, prog_name in chord_progression_map.items():
            available_progressions = self.progressions.get(prog_name, self.progressions['major_rich'])
            section_chord_pools[section] = random.choice(available_progressions)

        return {
            'final_key': final_key,
            'final_scale': final_scale,
            'section_chord_pools': section_chord_pools, # Mengganti chord_pool
            'chord_density': chord_density,
        }

    def expand_chord_progression(self, chord_pool, total_bars, chord_density, base_key):
        
        def transpose_chord(chord, from_key, to_key):
            notes = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}
            rev_notes = {v: k for k, v in notes.items()}
            
            match = re.match(r'([A-G][#b]?)(.*)', chord)
            if not match: return chord
            
            root, suffix = match.groups()
            
            try:
                from_pitch_name = from_key.replace('M','').replace('m','').strip().upper()
                to_pitch_name = to_key.replace('M','').replace('m','').strip().upper()
                
                from_pitch = notes.get(from_pitch_name, 0)
                to_pitch = notes.get(to_pitch_name, 0)
                interval = (to_pitch - from_pitch) % 12
                
                old_root_pitch = notes.get(root, 0)
                new_root_pitch = (old_root_pitch + interval) % 12
                new_root = rev_notes[new_root_pitch]
                
                if 'm' in chord and not 'maj' in suffix and not 'M' in suffix:
                    if 'm' not in suffix: suffix += 'm'
                elif not ('m' in chord or 'M' in chord or 'maj' in chord) and 'm' in suffix:
                     suffix = suffix.replace('m','')

                return new_root + suffix.replace('m7','m7').replace('maj7','maj7').replace('7','7')
            except Exception as e:
                logger.error(f"Error transposisi chord {chord} dari {from_key} ke {to_key}: {e}")
                return chord 

        # Pastikan chord_pool bukan None atau kosong
        if not chord_pool:
            chord_pool = ['C', 'G', 'Am', 'F'] # Fallback default
            logger.warning("Chord pool is empty, using default progression C-G-Am-F.")

        default_root_key_guess = 'C' # Default agar tidak error jika chord_pool kosong
        if chord_pool and isinstance(chord_pool[0], str):
            first_chord_name = chord_pool[0].split('/')[0].strip()
            # Cek apakah chord memiliki m atau M untuk menentukan tonality awal
            if 'm' in first_chord_name and not 'maj' in first_chord_name:
                default_root_key_guess = first_chord_name.replace('m', '') + 'm'
            elif 'M' in first_chord_name:
                default_root_key_guess = first_chord_name.replace('M', '')
            else:
                default_root_key_guess = first_chord_name.replace('M', '').replace('m', '') # Asumsi mayor jika tidak ada indikator
        
        transposed_pool = [transpose_chord(c, from_key=default_root_key_guess, to_key=base_key) for c in chord_pool]
        
        progression = []
        bar_count = 0
        
        while bar_count < total_bars:
            current_chord_index = bar_count % len(transposed_pool) 
            current_chord = transposed_pool[current_chord_index]

            if chord_density == 2.0:
                progression.append(current_chord)
                progression.append(current_chord)
                bar_count += 2
            elif chord_density == 0.5:
                next_chord_index = (current_chord_index + 1) % len(transposed_pool)
                next_chord = transposed_pool[next_chord_index]
                progression.append(f"{current_chord}/{next_chord}")
                bar_count += 1
            else:
                progression.append(current_chord)
                bar_count += 1

        return progression[:total_bars], transposed_pool 

    def modulate_key(self, current_key, scale, total_bars):
        """Modulasi yang lebih natural dan musical."""
        modulation_key = current_key
        modulation_bar = total_bars 
        
        # Kurangi frekuensi modulasi untuk lebih natural
        if total_bars >= 20 and random.random() < 0.5: 
            root = current_key.replace('m', '').replace('M', '')
            is_minor = 'm' in current_key or scale == 'minor'
            root_pitch = get_midi_pitch(root + '3')
            
            # Pilihan modulasi yang lebih conservative
            modulations = []
            modulations.append((5, 'Subdominant'))  # Lebih natural dari Dominant
            
            if is_minor:
                modulations.append((3, 'Relative Major'))  # Minor to Relative Major
            else:
                modulations.append((-3, 'Relative Minor'))  # Major to Relative Minor
            
            interval, mod_type = random.choice(modulations)
            
            new_pitch = (root_pitch + interval) % 12
            notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
            new_root = notes[new_pitch]
            
            if mod_type == 'Relative Major':
                modulation_key = new_root
            elif mod_type == 'Relative Minor':
                modulation_key = new_root + 'm'
            elif is_minor:
                modulation_key = new_root + 'm'
            else:
                modulation_key = new_root
                 
            modulation_bar = (total_bars // 3) * 2  # Modulasi di 2/3 lagu
            modulation_bar = modulation_bar - (modulation_bar % 4)
            
            logger.info(f"Natural Modulation: {current_key} -> {modulation_key} ({mod_type}) at bar {modulation_bar}")
            
        return modulation_key, modulation_bar

    def get_structure(self, total_bars):
        """Struktur lagu yang lebih natural dan balanced.
        Menambahkan Pre-Chorus dan Solo jika durasi memungkinkan.
        """
        total_bars = max(8, total_bars)
        total_bars = total_bars - (total_bars % 4) # Pastikan kelipatan 4 untuk struktur yang rapi
        
        structure = []
        current_bar = 0
        
        # Contoh alokasi bar untuk setiap bagian
        # Fleksibelitas yang lebih besar untuk durasi
        
        # Minimum bars untuk setiap section
        min_bars = {
            'INTRO': 2, 'VERSE': 4, 'PRE-CHORUS': 2, 'CHORUS': 4, 
            'BRIDGE': 4, 'SOLO': 4, 'OUTRO': 2
        }

        # Urutan default bagian
        section_order = ['INTRO', 'VERSE', 'PRE-CHORUS', 'CHORUS', 'VERSE', 'PRE-CHORUS', 'CHORUS', 'BRIDGE', 'SOLO', 'CHORUS', 'OUTRO']
        
        # Alokasi bars awal
        allocated_bars = {
            'INTRO': min(4, total_bars // 8),
            'VERSE': min(8, total_bars // 4),
            'PRE-CHORUS': min(4, total_bars // 10),
            'CHORUS': min(8, total_bars // 4),
            'BRIDGE': min(8, total_bars // 6),
            'SOLO': min(8, total_bars // 6),
            'OUTRO': min(4, total_bars // 8)
        }
        
        # Sesuaikan jika total_bars terlalu kecil
        if total_bars < 24: # Lagu pendek
            section_order = ['INTRO', 'VERSE', 'CHORUS', 'BRIDGE', 'OUTRO']
            allocated_bars = {
                'INTRO': 2, 'VERSE': max(4, total_bars // 3), 'CHORUS': max(4, total_bars // 3), 
                'BRIDGE': max(2, total_bars // 6), 'OUTRO': max(2, total_bars // 6)
            }
        elif total_bars < 32: # Lagu medium
            section_order = ['INTRO', 'VERSE', 'PRE-CHORUS', 'CHORUS', 'VERSE', 'CHORUS', 'BRIDGE', 'OUTRO']
        
        # Bangun struktur berdasarkan alokasi dan urutan
        for section_name in section_order:
            if current_bar >= total_bars:
                break

            bars_for_section = max(min_bars.get(section_name, 2), allocated_bars.get(section_name, 4))
            
            # Jangan sampai melebihi total_bars
            if current_bar + bars_for_section > total_bars:
                bars_for_section = total_bars - current_bar
                if bars_for_section < min_bars.get(section_name, 2): # Jika sisa terlalu kecil, gabungkan ke section sebelumnya
                    if structure:
                        structure[-1]['bars'] += bars_for_section
                        current_bar += bars_for_section
                    break # Keluar jika tidak bisa menambah section lagi
            
            if bars_for_section > 0:
                # Cek jika section terakhir ditambahkan, dan jika itu chorus, mungkin tambahkan nomor
                display_name = section_name
                if section_name == 'VERSE' or section_name == 'CHORUS':
                    count = sum(1 for s in structure if s['name'].startswith(section_name)) + 1
                    display_name = f"{section_name}{count}"

                structure.append({'name': display_name, 'bars': bars_for_section, 'start': current_bar})
                current_bar += bars_for_section
        
        # Penyesuaian akhir: Pastikan total bar sesuai permintaan, distribusikan sisa atau potong jika perlu
        if current_bar < total_bars:
            remaining = total_bars - current_bar
            if structure:
                structure[-1]['bars'] += remaining
            else: # Sangat jarang, tapi bisa terjadi jika total_bars sangat kecil
                structure.append({'name': 'INTRO', 'bars': total_bars, 'start': 0})
        elif current_bar > total_bars and structure:
            excess = current_bar - total_bars
            structure[-1]['bars'] -= excess

        # Hapus section dengan 0 bar
        return [s for s in structure if s['bars'] > 0]
    
    def generate_music_data(self, genre, duration_bars, key, user_melody_style, user_rhythm_style, final_instruments, custom_tempo, lyrics_theme):
        
        midi_creator = None
        final_key_feedback = "N/A"
        transposed_chord_pools_feedback = {} # Akan menyimpan chord pool per section
        
        try:
            genre_details = self.get_genre_details(genre, custom_tempo)
            
            dynamic_params = self.determine_dynamic_parameters(lyrics_theme, genre_details, key)

            final_key_initial = dynamic_params['final_key'] 
            final_scale = dynamic_params['final_scale']
            # *** PERUBAHAN UTAMA DI SINI ***
            # Mengambil progresi per section dari dynamic_params
            section_chord_pools_raw = dynamic_params['section_chord_pools']
            chord_density = dynamic_params['chord_density']
            
            instruments = final_instruments
            tempo = genre_details['tempo']
            time_signature = genre_details['time_signature']
            
            melody_style_name = user_melody_style or genre_details['default_melody_style']
            rhythm_style_name = user_rhythm_style or genre_details['default_rhythm_style']
            
            melody_style = self.melody_styles.get(melody_style_name, self.melody_styles['catchy'])
            rhythm_style = self.rhythm_styles.get(rhythm_style_name, self.rhythm_styles['standard'])
            bass_style = self.bass_styles.get(genre_details['bass_style'], self.bass_styles['simple'])
            drum_style = genre_details['drum_style']
            melody_fx_config = genre_details['melody_fx_config'] 
            ending_config = genre_details['ending_config'] 
            fill_in_style = genre_details['fill_in_style'] # Ambil fill-in style

            total_bars_effective = duration_bars
            if ending_config['type'] == 'SUDDEN_STOP':
                total_bars_effective = duration_bars - ending_config['duration_bars']
                if total_bars_effective <= 0: total_bars_effective = 8
            
            modulation_key, modulation_bar = self.modulate_key(final_key_initial, final_scale, total_bars_effective)
            
            # Gunakan RealisticMIDICreator
            midi_creator = RealisticMIDICreator(tempo, time_signature=time_signature)
            midi_creator.prepare_tracks(instruments)

            current_key_for_melody = final_key_initial
            base_pitch = get_midi_pitch(current_key_for_melody.replace('m','') + '4') 
            scale_pattern = self.scales.get(final_scale, self.scales['major'])
            scale_notes = [base_pitch + interval for interval in scale_pattern]
            
            # Gunakan RealisticMelodyGenerator
            melody_gen = RealisticMelodyGenerator(scale_notes, order=2, tempo=tempo, time_signature=time_signature)

            structure = self.get_structure(total_bars_effective) 
            
            # Persiapan chord progression untuk setiap section
            chord_progression_per_section = {}
            for sec in structure:
                section_name_clean = sec['name'].replace('1','').replace('2','').replace('3','').replace('4','') # Hapus angka dari nama section
                chord_pool_for_section = section_chord_pools_raw.get(section_name_clean, section_chord_pools_raw['VERSE']) # Fallback ke VERSE
                
                # Expand progresi untuk panjang section
                expanded_prog, transposed_pool_feedback = self.expand_chord_progression(
                    chord_pool=chord_pool_for_section, 
                    total_bars=sec['bars'],
                    chord_density=chord_density,
                    base_key=final_key_initial if sec['start'] < modulation_bar else modulation_key
                )
                chord_progression_per_section[sec['name']] = expanded_prog
                transposed_chord_pools_feedback[sec['name']] = transposed_pool_feedback

            current_time = 0.0
            bar_length = midi_creator.bar_length
            current_section_info = structure[0]
            section_index = 0
            
            kick_drum_pattern = [] # Simpan pola kick drum untuk diselaraskan dengan bass
            
            lyrics_words = simple_syllabify(lyrics_theme) if lyrics_theme else []
            lyrics_word_index = 0

            # *** PERUBAHAN UTAMA DI SINI ***
            # Semua instrumen bersuara sejak intro dimulai
            # Ini berarti semua track yang enabled harus mulai menambahkan note dari bar 0.
            # Logic sudah dirancang untuk ini dengan `current_time = 0.0`
            # dan iterasi melalui `total_bars_effective`.

            for bar_index in range(total_bars_effective):
                # Update current_section_info
                # Perbaiki: Cek apakah section_index masih valid sebelum mengakses structure
                if section_index < len(structure):
                    if bar_index >= current_section_info['start'] + current_section_info['bars']:
                        # Ini adalah transisi antar section
                        # Tambahkan fill-in drum di bar terakhir section sebelumnya atau bar transisi
                        # Perbaiki: Hanya tambahkan fill-in jika drum_track ada
                        if midi_creator.drum_track and bar_index > 0:
                            midi_creator.add_drum_fill_in(current_time - bar_length, drum_style) # Tambahkan di bar terakhir section sebelumnya
                            logger.info(f"Adding drum fill-in at end of section {current_section_info['name']}")
                        section_index += 1
                        if section_index < len(structure):
                            current_section_info = structure[section_index]
                            logger.info(f"Transitioning to section: {current_section_info['name']}")
                else: # Jika sudah melewati semua section, gunakan section terakhir yang tersedia
                    pass # Biarkan current_section_info tetap yang terakhir

                # Modulasi Kunci
                if bar_index == modulation_bar:
                    current_key_for_melody = modulation_key
                    base_pitch = get_midi_pitch(current_key_for_melody.replace('m','') + '4') 
                    scale_pattern = self.scales.get(final_scale, self.scales['major']) 
                    scale_notes = [base_pitch + interval for interval in scale_pattern]
                    melody_gen = RealisticMelodyGenerator(scale_notes, order=2, tempo=tempo, time_signature=time_signature)
                    
                # Ambil progresi chord untuk bar ini
                current_section_name_for_prog = current_section_info['name']
                local_bar_index_in_section = bar_index - current_section_info['start']
                
                # Fallback untuk progres jika ada masalah
                current_section_chords = chord_progression_per_section.get(current_section_name_for_prog)
                if not current_section_chords:
                    logger.warning(f"No specific chords for section {current_section_name_for_prog}, falling back to default.")
                    current_section_chords, _ = self.expand_chord_progression(
                        chord_pool=section_chord_pools_raw['VERSE'], 
                        total_bars=current_section_info['bars'],
                        chord_density=chord_density,
                        base_key=final_key_initial if current_section_info['start'] < modulation_bar else modulation_key
                    )
                    chord_progression_per_section[current_section_name_for_prog] = current_section_chords


                chord_raw = current_section_chords[local_bar_index_in_section % len(current_section_chords)]
                chord_for_this_bar = chord_raw.split('/')[0]
                
                midi_creator.apply_melody_effects(bar_index, current_time, melody_fx_config, current_section_info['name'])

                words_in_this_bar = []
                if melody_style.get('pattern_type') == 'syllabic' and lyrics_words:
                    num_words_for_bar = max(1, len(lyrics_words) // total_bars_effective) 
                    for _ in range(num_words_for_bar):
                        if lyrics_word_index < len(lyrics_words):
                            words_in_this_bar.append(lyrics_words[lyrics_word_index])
                            lyrics_word_index += 1
                    if bar_index == total_bars_effective -1 and lyrics_word_index < len(lyrics_words):
                         words_in_this_bar.extend(lyrics_words[lyrics_word_index:])
                         lyrics_word_index = len(lyrics_words)
                    
                
                if midi_creator.melody_track:
                    melody_data = melody_gen.generate_notes_for_bar(
                        time_start=current_time, 
                        root_pitch=base_pitch, 
                        style_config=melody_style,
                        current_chord_notes=chord_to_notes(chord_for_this_bar),
                        lyrics_words_this_bar=words_in_this_bar
                    )
                    for pitch, start, duration, velocity, effect_needed in melody_data:
                        midi_creator.melody_track.addNote(pitch, start, duration, velocity)

                if midi_creator.harmony_track:
                    harmony_density = 0.5 if chord_density == 2.0 else 1.0 
                    midi_creator.add_harmony_notes(current_time, chord_for_this_bar, density_factor=harmony_density)
                
                if midi_creator.rhythm_track:
                    midi_creator.add_rhythm_notes(current_time, chord_for_this_bar, rhythm_style, bar_index)
                
                # Perbaiki: Pastikan drum_style bukan 'none' sebelum memanggil add_drum_pattern
                if drum_style != 'none' and midi_creator.drum_track:
                    current_bar_end_time, kick_drum_pattern = midi_creator.add_drum_pattern(current_time, time_signature[0], drum_style)
                else:
                    current_bar_end_time = current_time + bar_length # Jika tidak ada drum, majukan waktu saja
                    kick_drum_pattern = [] # Kosongkan jika tidak ada drum
                
                if midi_creator.bass_track:
                    midi_creator.add_bass_notes(current_time, chord_for_this_bar, bass_style, kick_drum_pattern) 
                
                current_time = current_bar_end_time

            midi_creator.apply_ending(ending_config, total_bars_effective)
                
            logger.info(f"Realistic Composition Complete: {total_bars_effective} bars")
            
            final_key_feedback = f"{final_key_initial} {'→ ' + modulation_key if modulation_key != final_key_initial else ''}"
            
            return midi_creator, final_key_feedback, transposed_chord_pools_feedback
        
        except Exception as e:
            logging.error(f"Error during realistic music generation: {e}")
            final_key_feedback = f"Error: {str(e)}"
            
        return midi_creator, final_key_feedback, transposed_chord_pools_feedback

# ========== FLASK APPLICATION ==========

engine = RealisticMusicGenerationEngine()

def get_current_instruments_list():
    return sorted(list(INSTRUMENTS.keys()))

def render_main_page():
    """Mengembalikan HTML dengan tampilan Ardour-style yang colorful."""
    default_genre = 'neo_classic_metal' # Menggunakan underscore
    default_details = engine.get_genre_details(default_genre)

    genre_options = ""
    for genre in sorted(ALL_GENRES): 
        selected = 'selected' if genre == default_genre else ''
        genre_options += f'<option value="{genre}" {selected}>{genre.replace("_", " ").title()}</option>'

    instrument_override_html = ""
    all_instruments = sorted(get_current_instruments_list()) 
    
    for role in ['melody', 'harmony', 'rhythm', 'bass']:
        default_inst = default_details['instruments'].get(role, DEFAULT_INSTRUMENTS[role])
        options_html = '<option value="" selected>Gunakan Default Genre</option>'
        for name in all_instruments:
            options_html += f'<option value="{name}">{name}</option>'
        
        instrument_override_html += f"""
        <div class="input-group">
            <label for="{role}_instrument">{role.capitalize()} (Def: {default_inst.split(' ')[0] if default_inst else 'None'}...):</label>
            <select id="{role}_instrument" name="{role}_instrument">
                {options_html}
            </select>
        </div>
        """
        
    melody_style_options = '<option value="" selected>Auto (Genre Default)</option>'
    for style, config in MELODY_STYLES.items():
        melody_style_options += f'<option value="{style}">{config["description"]}</option>'
        
    rhythm_style_options = '<option value="" selected>Auto (Genre Default)</option>'
    for style, config in RHYTHM_STYLES.items():
        rhythm_style_options += f'<option value="{style}">{style.replace("_", " ").title()} ({config["complexity"]})</option>'

    HTML_TEMPLATE = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Ardour-Style Music Generator</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            :root {{
                --primary: #ff6b35;
                --secondary: #00d4aa;
                --accent: #ffd166;
                --background: #1a1d29;
                --card-bg: #252a3a;
                --text-light: #e8eaed;
                --text-muted: #8b94a7;
                --success: #00c853;
                --warning: #ff9800;
                --error: #f44336;
            }}
            
            * {{
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }}
            
            body {{
                font-family: 'Inter', sans-serif;
                background: linear-gradient(135deg, var(--background) 0%, #2d1b69 100%);
                color: var(--text-light);
                min-height: 100vh;
                padding: 20px;
            }}
            
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background: rgba(37, 42, 58, 0.95);
                backdrop-filter: blur(10px);
                border-radius: 20px;
                padding: 40px;
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.5);
                border: 1px solid rgba(255, 255, 255, 0.1);
            }}
            
            .header {{
                text-align: center;
                margin-bottom: 40px;
                background: linear-gradient(135deg, var(--primary), var(--secondary));
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }}
            
            .header h1 {{
                font-size: 3rem;
                font-weight: 700;
                margin-bottom: 10px;
                letter-spacing: -0.5px;
            }}
            
            .header p {{
                font-size: 1.2rem;
                color: var(--text-muted);
                font-weight: 400;
            }}
            
            .info-box {{
                background: linear-gradient(135deg, rgba(255, 107, 53, 0.1), rgba(0, 212, 170, 0.1));
                border: 1px solid rgba(255, 107, 53, 0.3);
                color: var(--text-light);
                padding: 20px;
                border-radius: 12px;
                margin-bottom: 30px;
                position: relative;
                overflow: hidden;
            }}
            
            .info-box::before {{
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 2px;
                background: linear-gradient(90deg, var(--primary), var(--secondary));
            }}
            
            .form-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 25px;
                margin-bottom: 30px;
            }}
            
            .form-section {{
                background: rgba(255, 255, 255, 0.05);
                border-radius: 15px;
                padding: 25px;
                border: 1px solid rgba(255, 255, 255, 0.1);
                transition: all 0.3s ease;
            }}
            
            .form-section:hover {{
                background: rgba(255, 255, 255, 0.08);
                border-color: rgba(255, 107, 53, 0.3);
            }}
            
            .form-section h3 {{
                color: var(--accent);
                margin-bottom: 20px;
                font-size: 1.3rem;
                font-weight: 600;
                display: flex;
                align-items: center;
                gap: 10px;
            }}
            
            .form-section h3::before {{
                content: '▶';
                color: var(--primary);
                font-size: 0.8em;
            }}
            
            .input-group {{
                margin-bottom: 20px;
            }}
            
            .input-group label {{
                display: block;
                margin-bottom: 8px;
                color: var(--text-light);
                font-weight: 500;
                font-size: 0.9rem;
            }}
            
            select, input[type="number"], input[type="text"], textarea {{
                width: 100%;
                padding: 12px 16px;
                background: rgba(255, 255, 255, 0.1);
                border: 1px solid rgba(255, 255, 255, 0.2);
                border-radius: 8px;
                color: var(--text-light);
                font-size: 14px;
                transition: all 0.3s ease;
            }}
            
            select:focus, input:focus, textarea:focus {{
                outline: none;
                border-color: var(--primary);
                background: rgba(255, 255, 255, 0.15);
                box-shadow: 0 0 0 3px rgba(255, 107, 53, 0.1);
            }}
            
            textarea {{
                resize: vertical;
                min-height: 80px;
            }}
            
            .generate-btn {{
                background: linear-gradient(135deg, var(--primary), var(--secondary));
                color: white;
                border: none;
                padding: 18px 40px;
                border-radius: 12px;
                font-size: 1.1rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.3s ease;
                width: 100%;
                margin-top: 20px;
                position: relative;
                overflow: hidden;
            }}
            
            .generate-btn:hover {{
                transform: translateY(-2px);
                box-shadow: 0 10px 30px rgba(255, 107, 53, 0.3);
            }}
            
            .generate-btn:disabled {{
                opacity: 0.6;
                cursor: not-allowed;
                transform: none;
            }}
            
            .spinner {{
                border: 3px solid rgba(255, 255, 255, 0.3);
                border-radius: 50%;
                border-top: 3px solid white;
                width: 20px;
                height: 20px;
                animation: spin 1s linear infinite;
                display: none;
                margin-left: 10px;
            }}
            
            @keyframes spin {{
                0% {{ transform: rotate(0deg); }}
                100% {{ transform: rotate(360deg); }}
            }}
            
            .result-box {{
                background: linear-gradient(135deg, rgba(0, 212, 170, 0.1), rgba(255, 107, 53, 0.1));
                border: 1px solid rgba(0, 212, 170, 0.3);
                border-radius: 15px;
                padding: 30px;
                margin-top: 30px;
                display: none;
            }}
            
            .result-header {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 20px;
            }}
            
            .result-header h3 {{
                color: var(--success);
                font-size: 1.5rem;
            }}
            
            .metadata-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
                margin-bottom: 25px;
            }}
            
            .metadata-item {{
                background: rgba(255, 255, 255, 0.05);
                padding: 15px;
                border-radius: 8px;
                border-left: 4px solid var(--primary);
            }}
            
            .metadata-label {{
                font-size: 0.8rem;
                color: var(--text-muted);
                margin-bottom: 5px;
            }}
            
            .metadata-value {{
                font-size: 1.1rem;
                font-weight: 600;
                color: var(--text-light);
            }}
            
            .audio-player {{
                width: 100%;
                margin: 25px 0;
                border-radius: 10px;
                background: rgba(255, 255, 255, 0.05);
            }}
            
            .download-links {{
                display: flex;
                gap: 15px;
                flex-wrap: wrap;
            }}
            
            .download-btn {{
                background: rgba(255, 255, 255, 0.1);
                color: var(--text-light);
                text-decoration: none;
                padding: 12px 24px;
                border-radius: 8px;
                transition: all 0.3s ease;
                border: 1px solid rgba(255, 255, 255, 0.2);
                display: flex;
                align-items: center;
                gap: 8px;
            }}
            
            .download-btn:hover {{
                background: rgba(255, 255, 255, 0.2);
                transform: translateY(-1px);
            }}
            
            .error-box {{
                background: linear-gradient(135deg, rgba(244, 67, 54, 0.1), rgba(255, 152, 0, 0.1));
                border: 1px solid rgba(244, 67, 54, 0.3);
                color: var(--text-light);
                padding: 20px;
                border-radius: 12px;
                margin-top: 20px;
                display: none;
            }}
            
            @media (max-width: 768px) {{
                .container {{
                    padding: 20px;
                }}
                
                .header h1 {{
                    font-size: 2rem;
                }}
                
                .form-grid {{
                    grid-template-columns: 1fr;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🎵 Ardour-Style Music Generator</h1>
                <p>Professional-grade AI Music Composition with Realistic Output</p>
            </div>
            
            <div class="info-box">
                <strong>✨ Enhanced Bass & Sub-Bass Mode Active</strong>
                <p>Now generating professional-quality music with powerful bass, sub-bass enhancement, and Ardour-style mixing.</p>
            </div>
            
            <form id="music-form" action="/generate_music" method="POST">
                <div class="form-grid">
                    <div class="form-section">
                        <h3>🎼 Composition Setup</h3>
                        <div class="input-group">
                            <label for="genre">Music Genre</label>
                            <select id="genre" name="genre" required>
                                {genre_options}
                            </select>
                        </div>
                        <div class="input-group">
                            <label for="key">Key Signature</label>
                            <input type="text" id="key" name="key" value="Em" required placeholder="e.g., C, Am, G#m">
                        </div>
                        <div class="input-group">
                            <label for="duration_bars">Duration (Bars)</label>
                            <input type="number" id="duration_bars" name="duration_bars" value="16" min="8" max="64" required>
                        </div>
                    </div>
                    
                    <div class="form-section">
                        <h3>🎹 Musical Expression</h3>
                        <div class="input-group">
                            <label for="lyrics">Theme/Lyrics Inspiration</label>
                            <textarea id="lyrics" name="lyrics" placeholder="Describe the mood, story, or theme of your composition..."></textarea>
                        </div>
                        <div class="input-group">
                            <label for="custom_tempo">Custom Tempo (BPM)</label>
                            <input type="number" id="custom_tempo" name="custom_tempo" placeholder="Auto (genre default)">
                        </div>
                    </div>
                    
                    <div class="form-section">
                        <h3>🎸 Style Overrides</h3>
                        <div class="input-group">
                            <label for="melody_style">Melody Style</label>
                            <select id="melody_style" name="melody_style">
                                {melody_style_options}
                            </select>
                        </div>
                        <div class="input-group">
                            <label for="rhythm_style">Rhythm Style</label>
                            <select id="rhythm_style" name="rhythm_style">
                                {rhythm_style_options}
                            </select>
                        </div>
                    </div>
                    
                    <div class="form-section">
                        <h3>🎛️ Instrumentation</h3>
                        {instrument_override_html}
                    </div>
                </div>
                
                <button type="submit" class="generate-btn" id="generate-button">
                    🎹 Generate Professional Composition
                    <div id="loading-spinner" class="spinner"></div>
                </button>
            </form>
            
            <div id="result" class="result-box">
                <div class="result-header">
                    <h3>🎉 Composition Ready!</h3>
                </div>
                
                <div class="metadata-grid">
                    <div class="metadata-item">
                        <div class="metadata-label">Key</div>
                        <div class="metadata-value" id="meta-key">-</div>
                    </div>
                    <div class="metadata-item">
                        <div class="metadata-label">Tempo</div>
                        <div class="metadata-value" id="meta-tempo">-</div>
                    </div>
                    <div class="metadata-item">
                        <div class="metadata-label">Chord Density</div>
                        <div class="metadata-value" id="meta-density">-</div>
                    </div>
                    <div class="metadata-item">
                        <div class="metadata-label">Progression</div>
                        <div class="metadata-value" id="meta-progression">-</div>
                    </div>
                </div>
                
                <div class="metadata-item">
                    <div class="metadata-label">Instruments</div>
                    <div class="metadata-value" id="meta-instruments">-</div>
                </div>

                <audio id="audio-player" class="audio-player" controls preload="none"></audio>
                
                <div class="download-links">
                    <a id="midi-link" class="download-btn" href="#" download>
                        📥 Download MIDI
                    </a>
                    <a id="mp3-link" class="download-btn" href="#" download>
                        🎧 Download MP3
                    </a>
                </div>
            </div>
            
            <div id="error-box" class="error-box">
                <h3>❌ Composition Error</h3>
                <p id="error-message"></p>
            </div>
        </div>

        <script>
            document.getElementById('music-form').addEventListener('submit', function(e) {{
                e.preventDefault();

                const form = e.target;
                const formData = new FormData(form);
                
                const resultDiv = document.getElementById('result');
                const errorDiv = document.getElementById('error-box');
                const generateButton = document.getElementById('generate-button');
                const loadingSpinner = document.getElementById('loading-spinner');
                
                resultDiv.style.display = 'none';
                errorDiv.style.display = 'none';
                generateButton.disabled = true;
                loadingSpinner.style.display = 'inline-block';
                generateButton.textContent = ' Composing...';

                fetch(form.action, {{
                    method: 'POST',
                    body: formData,
                }})
                .then(response => {{
                    loadingSpinner.style.display = 'none';
                    generateButton.disabled = false;
                    generateButton.textContent = '🎹 Generate Professional Composition';
                    if (!response.ok) {{
                        return response.json().then(errorData => {{ throw new Error(errorData.message || 'Server error'); }});
                    }}
                    return response.json();
                }})
                .then(data => {{
                    if (data.status === 'success') {{
                        resultDiv.style.display = 'block';
                        
                        document.getElementById('meta-key').textContent = data.final_key;
                        document.getElementById('meta-tempo').textContent = data.tempo + ' BPM';
                        document.getElementById('meta-density').textContent = data.chord_density;
                        
                        // Menampilkan progresi per section
                        let progHtml = '';
                        for (const section in data.chord_progression_pool) {{
                            progHtml += `<strong>${{section}}</strong>: ${{data.chord_progression_pool[section].join(' - ')}}<br>`;
                        }}
                        document.getElementById('meta-progression').innerHTML = progHtml;
                        
                        const instMap = data.instrument_used;
                        let instString = '';
                        for (const role in instMap) {{
                            instString += `${{role.toUpperCase()}}: ${{instMap[role]}} • `;
                        }}
                        document.getElementById('meta-instruments').textContent = instString.slice(0, -2);

                        const audioPlayer = document.getElementById('audio-player');
                        audioPlayer.src = data.audio_url;
                        audioPlayer.load();

                        document.getElementById('midi-link').href = data.midi_url;
                        document.getElementById('mp3-link').href = data.audio_url;

                    }} else {{
                        errorDiv.style.display = 'block';
                        document.getElementById('error-message').textContent = 'Error: ' + data.message;
                    }}
                }})
                .catch(error => {{
                    loadingSpinner.style.display = 'none';
                    generateButton.disabled = false;
                    generateButton.textContent = '🎹 Generate Professional Composition';
                    errorDiv.style.display = 'block';
                    document.getElementById('error-message').textContent = 'Connection error: ' + error.message;
                }});
            }});
        </script>
    </body>
    </html>
    """
    
    return render_template_string(HTML_TEMPLATE)

@app.route('/')
def index():
    return render_main_page() 

@app.route('/static/audio_output/<filename>')
def serve_audio(filename):
    return send_from_directory(AUDIO_OUTPUT_DIR, filename)

def convert_midi_to_mp3(midi_path, mp3_path, soundfont_path):
    wav_path = mp3_path.with_suffix('.wav')
    
    try:
        if not soundfont_path.exists():
             logger.error(f"Soundfont file not found at: {soundfont_path}")
             raise FileNotFoundError(f"Soundfont missing: {soundfont_path}")

        logger.info(f"Converting MIDI to WAV: {midi_path} -> {wav_path}")
        subprocess.run(
            [FLUIDSYNTH_EXE, "-ni", "-g", "1.0", str(soundfont_path), str(midi_path), "-F", str(wav_path), "-r", "44100"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
    except FileNotFoundError:
        logger.error(f"'{FLUIDSYNTH_EXE}' or Soundfont not found. Skipping WAV conversion.")
        return False
    except subprocess.CalledProcessError as e:
        logger.error(f"FluidSynth error: {e.stderr.decode()}")
        return False

    try:
        logger.info(f"Converting WAV to MP3: {wav_path} -> {mp3_path}")
        subprocess.run(
            [
                FFMPEG_EXE, "-y", "-i", str(wav_path), 
                "-codec:a", "libmp3lame", "-b:a", "192k", 
                "-af", "compand=attacks=0:decays=0.3:points=-80/-80|-30/-10|0/0",
                str(mp3_path)
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
    except FileNotFoundError:
        logger.error(f"'{FFMPEG_EXE}' not found. Skipping MP3 conversion.")
        return False
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg error: {e.stderr.decode()}")
        return False
    finally:
        if wav_path.exists():
            os.remove(wav_path)

    return True

def apply_audio_mastering(input_audio_path, output_audio_path):
    """Menerapkan audio mastering untuk hasil yang lebih balanced seperti studio recording."""
    try:
        master = EnhancedAudioMastering()
        success = master.master_audio(input_audio_path, output_audio_path)
        if success:
            logger.info(f"Audio mastering dengan bass boost applied successfully: {output_audio_path}")
        else:
            logger.warning(f"Audio mastering failed, using original file: {input_audio_path}")
        return success
    except Exception as e:
        logger.error(f"Error in audio mastering: {e}")
        # Fallback: copy original file
        shutil.copy2(input_audio_path, output_audio_path)
        return False

@app.route('/generate_music', methods=['POST'])
def generate_music():
    try:
        genre = request.form.get('genre', 'rock')
        duration_bars = int(request.form.get('duration_bars', 16))
        key = request.form.get('key', 'Am')
        
        user_melody_style = request.form.get('melody_style')
        user_rhythm_style = request.form.get('rhythm_style')
        
        lyrics_theme = request.form.get('lyrics', '') 
        custom_tempo_str = request.form.get('custom_tempo')
        custom_tempo = int(custom_tempo_str) if custom_tempo_str and custom_tempo_str.isdigit() else None
        
        override_instruments_input = {
            'melody': request.form.get('melody_instrument'),
            'harmony': request.form.get('harmony_instrument'),
            'rhythm': request.form.get('rhythm_instrument'),
            'bass': request.form.get('bass_instrument'),
        }
        
        genre_details = engine.get_genre_details(genre, custom_tempo)
        final_instruments = genre_details['instruments'].copy()
        
        for role, name in override_instruments_input.items():
            if name: 
                final_instruments[role] = name
        
        midi_creator, final_key_feedback, transposed_chord_pools_feedback = engine.generate_music_data( # Perubahan di sini
            genre=genre,
            duration_bars=duration_bars,
            key=key,
            user_melody_style=user_melody_style,
            user_rhythm_style=user_rhythm_style,
            final_instruments=final_instruments,
            custom_tempo=genre_details['tempo'],
            lyrics_theme=lyrics_theme
        )
        
        if midi_creator is None:
             raise Exception(final_key_feedback)

        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        hash_input = f"{genre}-{midi_creator.tempo}-{lyrics_theme}-{timestamp}"
        file_hash = hashlib.sha1(hash_input.encode()).hexdigest()[:8]
        
        base_filename = f"composition_{genre}_{file_hash}"
        midi_filename = f"{base_filename}.mid"
        mp3_filename = f"{base_filename}.mp3"
        mastered_mp3_filename = f"{base_filename}_mastered.mp3"
        
        midi_path = AUDIO_OUTPUT_DIR / midi_filename
        mp3_path = AUDIO_OUTPUT_DIR / mp3_filename
        mastered_mp3_path = AUDIO_OUTPUT_DIR / mastered_mp3_filename
        
        midi_creator.save_midi(midi_path)
        logger.info(f"Realistic MIDI saved to {midi_path}")

        conversion_success = convert_midi_to_mp3(midi_path, mp3_path, SOUNDFONT_PATH)
        
        # Apply audio mastering jika konversi berhasil
        if conversion_success and mp3_path.exists():
            mastering_success = apply_audio_mastering(mp3_path, mastered_mp3_path)
            if mastering_success:
                final_audio_path = mastered_mp3_path
                final_audio_filename = mastered_mp3_filename
                logger.info("Audio mastering dengan bass boost applied successfully")
            else:
                final_audio_path = mp3_path
                final_audio_filename = mp3_filename
                logger.info("Using non-mastered audio (mastering failed)")
        else:
            final_audio_path = mp3_path if mp3_path.exists() else midi_path
            final_audio_filename = mp3_filename if mp3_path.exists() else midi_filename
        
        midi_url = f'/static/audio_output/{midi_filename}'
        audio_url = f'/static/audio_output/{final_audio_filename}'

        cleanup_old_files(AUDIO_OUTPUT_DIR)
        
        feedback_params = engine.determine_dynamic_parameters(lyrics_theme, genre_details, key)
        density_map = {2.0: 'Sparse', 1.0: 'Balanced', 0.5: 'Dense'}
        
        return jsonify({
            'status': 'success',
            'message': 'Professional composition dengan bass boost generated successfully.',
            'midi_url': midi_url,
            'audio_url': audio_url,
            'instrument_used': final_instruments,
            'tempo': genre_details['tempo'],
            'final_key': final_key_feedback,
            'chord_density': density_map.get(feedback_params['chord_density'], 'Dynamic'),
            'genre': genre,
            'chord_progression_pool': transposed_chord_pools_feedback # Perubahan di sini
        })

    except Exception as e:
        logger.exception("Realistic music generation failed")
        return jsonify({'status': 'error', 'message': str(e)}), 500

def cleanup_old_files(directory):
    now = time.time()
    one_hour_ago = now - 3600 
    
    for item in directory.iterdir():
        if item.is_file():
            try:
                if item.stat().st_mtime < one_hour_ago:
                    os.remove(item)
                    logger.info(f"Cleaned up old file: {item.name}")
            except OSError as e:
                logger.error(f"Error cleaning up file {item.name}: {e}")


if __name__ == '__main__':
    # Initialize the realistic generator
    try:
        # MODIFIKASI: Meneruskan tempo dan time_signature default
        test_scale_notes = [get_midi_pitch('C4') + i for i in ENHANCED_SCALES['major']]
        _ = RealisticMelodyGenerator(test_scale_notes, tempo=120, time_signature=(4,4))
    except Exception as e:
        logger.warning(f"Error during RealisticMelodyGenerator init: {e}")
        
    cleanup_old_files(AUDIO_OUTPUT_DIR)
    
    if shutil.which(FLUIDSYNTH_EXE) is None:
        logger.warning(f"'{FLUIDSYNTH_EXE}' not found. MP3 conversion will be skipped.")
    if shutil.which(FFMPEG_EXE) is None:
        logger.warning(f"'{FFMPEG_EXE}' not found. MP3 conversion will be skipped.")
    if not SOUNDFONT_PATH.exists():
        logger.warning(f"Soundfont not found at {SOUNDFONT_PATH}. MP3 conversion will fail.")

    app.run(debug=True, host='0.0.0.0', port=5000)


