'''
Docstring for pipelines.oscar

Full pipeline for the Oscar project, combining barcode scanning and other processing steps. 
'''

bins = [
    {"name": "trash", "bus": 1, "address": 0x21, "mux_channel": 0, "beam_pin": 17},
    {"name": "recycling", "bus": 1, "address": 0x22, "mux_channel": 1, "beam_pin": 27},
    {"name": "compost", "bus": 1, "address": 0x23, "mux_channel": 2, "beam_pin": 22},]