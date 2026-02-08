import numpy as np
import json
import matplotlib.pyplot as plt

class LFSR_32bit:
    def __init__(self, seed: int, taps: tuple = (32, 22, 2, 1)):
        if seed == 0:
            raise ValueError("Seed value cannot be zero.")
        self.state = seed
        self.taps = taps
        self.width = 32
        self._check_validity()
        
    # region private function
    def _check_validity(self):
        max_tap = max(self.taps)
        if max_tap > self.width or min(self.taps) < 1:
            raise ValueError(
                "Tap positions must be within the range of the LFSR width."
            )

    def _toggle(self):
        fb = 0
        for t in self.taps:
            fb ^= (self.state >> (t - 1)) & 1  # XOR the tap bits

        self.state = (self.state >> 1) | (fb << (self.width - 1))  # Shift right and insert feedback bit at MSB
    
    def _get_state_2(self):
        return ((self.state >> 31) ^ (self.state >> 21)) & 1
    
    def _get_state_4(self):
        return ((self.state >> 31) ^ (self.state >> 24) ^ (self.state >> 16) ^ (self.state >> 7)) & 0x3
    
    def _get_state_8(self):
        return ((self.state >> 31) ^ (self.state >> 26) ^ (self.state >> 20) ^ (self.state >> 13) ^ (self.state >> 7)) & 0x7

    def _get_state_16(self):
        return (self.state ^ (self.state >> 11) ^ (self.state >> 23) ^ (self.state >> 7)) & 0xF
    
    def _get_state_whitening(self, width: int = 8):
        
        if width == 2:
            return self._get_state_2()
        elif width == 4:
            return self._get_state_4()
        elif width == 8:
            return self._get_state_8()
        elif width == 16:
            return self._get_state_16()    
        else:
            raise ValueError("Unsupported width.")
    # endregion
    
    # region public function
    def get_state(self):
        return self.state
    
    def pick_number(self, width: int):
        """
        pick number and toggle LFSR state
        
        :param width: width of the number to be picked
        """
        out = self._get_state_whitening(width)
        self._toggle()
        return out

    def reset(self, seed: int):
        """
        LFSR reset with seed value
        
        :param seed: LFSR seed value @ non-zero integer
        """
        if seed == 0:
            raise ValueError("Seed value cannot be zero.")
        self.state = seed
    # endregion

def test_lfsr(seed:int, width: int, h_res:int, v_res:int, lfsr_option:int, mask_arr: np.ndarray, frame:int):
    
    lfsr = LFSR_32bit(seed)
    lfsr_output = 0    
    out = np.zeros((v_res, h_res), dtype=int)
    
    for v_pos in range(v_res):
        for h_pos in range(h_res):
            
            mask_idx_v = v_pos % 4
            mask_idx_h = h_pos % 4
            
            if lfsr_option == 1:   
                if mask_idx_h == 0:
                    lfsr_output = lfsr.pick_number(width)
            elif lfsr_option == 2:                
                if h_pos == 0:
                    if mask_idx_v == 0:
                        seed_temp = lfsr.get_state()
                        lfsr_output = lfsr.pick_number(width)
                    else:
                        lfsr.reset(seed_temp)
                elif mask_idx_h == 0:
                    lfsr_output =  lfsr.pick_number(width)
            else:
                pass                    
                
            idx = mask_idx_v * 4 + mask_idx_h
            
            if mask_arr[(lfsr_output + frame)% width] >> idx & 1 == 1:
                out[v_pos, h_pos] = 1
            else:
                out[v_pos, h_pos] = 0    
    return out


if __name__ == "__main__":
    
    with open('mask.json', 'r') as f:
        mask_data = json.load(f)    
    
    test_mask_arr = np.array([int(mask_data[f"p_mask_{i:02d}"], 16) for i in range(16)], dtype=np.uint16)    
    test_frame = 10
    test_hres = 5120
    test_vres = 2880
    test_seed = 46
    test_cycle_length = 8
    test_lfsr_option = 2
    
    test_output = np.zeros([test_frame, test_vres, test_hres])
    for frame in range(10):
        test_output[frame] = test_lfsr(test_seed, test_cycle_length, test_hres, test_vres, test_lfsr_option, test_mask_arr,frame)
        print(f"done_{frame}")
    
                
    print("done")
