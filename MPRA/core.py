import numpy as np
import LFSR as lfsr

class MPRA_Core:
    def __init__(self, i_param: dict, m_param:dict, i_data: tuple):
        self.h_resol = i_param.get("i_h_resol", 0)
        self.v_resol = i_param.get("i_v_resol", 0)
        self.i_data_r = i_data[0]                                               # [10:0] Red input data, 11bit vcode afther voltage dth
        self.i_data_g = i_data[1]                                               # [10:0] Green input data, 11bit vcode afther voltage dth
        self.i_data_b = i_data[2]                                               # [10:0] Blue input data, 11bit vcode afther voltage dth
        self.vtop_r_dbv = m_param.get("m_vtop_r", 0)                            # [10:0] pgamma top voltage of Current DBV (red)
        self.vtop_g_dbv = m_param.get("m_vtop_g", 0)                            # [10:0] pgamma top voltage of Current DBV (green)
        self.vtop_b_dbv = m_param.get("m_vtop_b", 0)                            # [10:0] pgamma top voltage of Current DBV (blue)
        self.vbot_r_dbv = m_param.get("m_vbot_r", 0)                            # [10:0] pgamma bottom voltage of Current DBV (red)
        self.vbot_g_dbv = m_param.get("m_vbot_g", 0)                            # [10:0] pgamma bottom voltage of Current DBV (green)
        self.vbot_b_dbv = m_param.get("m_vbot_b", 0)                            # [10:0] pgamma bottom voltage of Current DBV (blue)

    def parameter_setup(self, p_param: dict):
        # region switches and options
        self.mpra_bypass        = p_param.get("p_mpra_bypass", 0)               # [0:0] MPRA bypass (0: normal operation, 1: bypass)
        self.mpra_en            = p_param.get("p_mpra_en", 0)                   # [0:0] MPRA enable (0: disable, 1: enable)        
        self.emit_ctrl_sw       = p_param.get("p_emit_ctrl_sw", 0)              # [0:0] emission control switch (0: off, 1: on)
        self.lfsr_option        = p_param.get("p_lfsr_option", 0)               # [1:0] lfsr option (0: off, 1: toggle per 4x1, 2: toggle per 4x4, 3: reserved)
        # endregion
        
        # region black_voltage_control
        self.vtop_r_ref             = p_param.get("p_vtop_r_ref", 0)            # [10:0] pgamma top voltage of Target DBV (red) 
        self.vtop_g_ref             = p_param.get("p_vtop_g_ref", 0)            # [10:0] pgamma top voltage of Target DBV (green)
        self.vtop_b_ref             = p_param.get("p_vtop_b_ref", 0)            # [10:0] pgamma top voltage of Target DBV (blue)
        self.vbot_r_ref             = p_param.get("p_vbot_r_ref", 0)            # [10:0] pgamma bottom voltage of Target DBV (red)
        self.vbot_g_ref             = p_param.get("p_vbot_g_ref", 0)            # [10:0] pgamma bottom voltage of Target DBV (green)
        self.vbot_b_ref             = p_param.get("p_vbot_b_ref", 0)            # [10:0] pgamma bottom voltage of Target DBV (blue)
        self.black_vcode_th_r     = p_param.get("p_black_vcode_th_r", 0)        # [10:0] black vcode threshold (red)
        self.black_vcode_th_g     = p_param.get("p_black_vcode_th_g", 0)        # [10:0] black vcode threshold (green)
        self.black_vcode_th_b     = p_param.get("p_black_vcode_th_b", 0)        # [10:0] black vcode threshold (blue)
        self.target_vcode_r       = p_param.get("p_target_vcode_r", 0)          # [10:0] target vcode (red)
        self.target_vcode_g       = p_param.get("p_target_vcode_g", 0)          # [10:0] target vcode (green)
        self.target_vcode_b       = p_param.get("p_target_vcode_b", 0)          # [10:0] target vcode (blue)
        # endregion
        
        # region spatiotemporal_dithering
        self.mask_r             = np.arange(16, dtype=np.uint16)        
        self.mask_r[0]          = p_param.get("p_mask_00_r", 0)                 # [15:0] mask 0 (red)
        self.mask_r[1]          = p_param.get("p_mask_01_r", 0)                 # [15:0] mask 1 (red)
        self.mask_r[2]          = p_param.get("p_mask_02_r", 0)                 # [15:0] mask 2 (red)
        self.mask_r[3]          = p_param.get("p_mask_03_r", 0)                 # [15:0] mask 3 (red)
        self.mask_r[4]          = p_param.get("p_mask_04_r", 0)                 # [15:0] mask 4 (red)
        self.mask_r[5]          = p_param.get("p_mask_05_r", 0)                 # [15:0] mask 5 (red)
        self.mask_r[6]          = p_param.get("p_mask_06_r", 0)                 # [15:0] mask 6 (red)
        self.mask_r[7]          = p_param.get("p_mask_07_r", 0)                 # [15:0] mask 7 (red)
        self.mask_r[8]          = p_param.get("p_mask_08_r", 0)                 # [15:0] mask 8 (red)
        self.mask_r[9]          = p_param.get("p_mask_09_r", 0)                 # [15:0] mask 9 (red)
        self.mask_r[10]         = p_param.get("p_mask_10_r", 0)                 # [15:0] mask 10 (red)
        self.mask_r[11]         = p_param.get("p_mask_11_r", 0)                 # [15:0] mask 11 (red)
        self.mask_r[12]         = p_param.get("p_mask_12_r", 0)                 # [15:0] mask 12 (red)
        self.mask_r[13]         = p_param.get("p_mask_13_r", 0)                 # [15:0] mask 13 (red)
        self.mask_r[14]         = p_param.get("p_mask_14_r", 0)                 # [15:0] mask 14 (red)
        self.mask_r[15]         = p_param.get("p_mask_15_r", 0)                 # [15:0] mask 15 (red)        
        self.mask_g             = np.arange(16, dtype=np.uint16)
        self.mask_g[0]          = p_param.get("p_mask_00_g", 0)                 # [15:0] mask 0 (green)
        self.mask_g[1]          = p_param.get("p_mask_01_g", 0)                 # [15:0] mask 1 (green)
        self.mask_g[2]          = p_param.get("p_mask_02_g", 0)                 # [15:0] mask 2 (green)
        self.mask_g[3]          = p_param.get("p_mask_03_g", 0)                 # [15:0] mask 3 (green)
        self.mask_g[4]          = p_param.get("p_mask_04_g", 0)                 # [15:0] mask 4 (green)
        self.mask_g[5]          = p_param.get("p_mask_05_g", 0)                 # [15:0] mask 5 (green)
        self.mask_g[6]          = p_param.get("p_mask_06_g", 0)                 # [15:0] mask 6 (green)
        self.mask_g[7]          = p_param.get("p_mask_07_g", 0)                 # [15:0] mask 7 (green)
        self.mask_g[8]          = p_param.get("p_mask_08_g", 0)                 # [15:0] mask 8 (green)
        self.mask_g[9]          = p_param.get("p_mask_09_g", 0)                 # [15:0] mask 9 (green)
        self.mask_g[10]         = p_param.get("p_mask_10_g", 0)                 # [15:0] mask 10 (green)
        self.mask_g[11]         = p_param.get("p_mask_11_g", 0)                 # [15:0] mask 11 (green)
        self.mask_g[12]         = p_param.get("p_mask_12_g", 0)                 # [15:0] mask 12 (green)
        self.mask_g[13]         = p_param.get("p_mask_13_g", 0)                 # [15:0] mask 13 (green)
        self.mask_g[14]         = p_param.get("p_mask_14_g", 0)                 # [15:0] mask 14 (green) 
        self.mask_g[15]         = p_param.get("p_mask_15_g", 0)                 # [15:0] mask 15 (green)        
        self.mask_b             = np.arange(16, dtype=np.uint16)
        self.mask_b[0]          = p_param.get("p_mask_00_b", 0)                 # [15:0] mask 0 (blue)
        self.mask_b[1]          = p_param.get("p_mask_01_b", 0)                 # [15:0] mask 1 (blue)
        self.mask_b[2]          = p_param.get("p_mask_02_b", 0)                 # [15:0] mask 2 (blue)
        self.mask_b[3]          = p_param.get("p_mask_03_b", 0)                 # [15:0] mask 3 (blue)
        self.mask_b[4]          = p_param.get("p_mask_04_b", 0)                 # [15:0] mask 4 (blue)
        self.mask_b[5]          = p_param.get("p_mask_05_b", 0)                 # [15:0] mask 5 (blue)
        self.mask_b[6]          = p_param.get("p_mask_06_b", 0)                 # [15:0] mask 6 (blue)
        self.mask_b[7]          = p_param.get("p_mask_07_b", 0)                 # [15:0] mask 7 (blue)
        self.mask_b[8]          = p_param.get("p_mask_08_b", 0)                 # [15:0] mask 8 (blue)
        self.mask_b[9]          = p_param.get("p_mask_09_b", 0)                 # [15:0] mask 9 (blue)
        self.mask_b[10]         = p_param.get("p_mask_10_b", 0)                 # [15:0] mask 10 (blue)
        self.mask_b[11]         = p_param.get("p_mask_11_b", 0)                 # [15:0] mask 11 (blue)
        self.mask_b[12]         = p_param.get("p_mask_12_b", 0)                 # [15:0] mask 12 (blue)
        self.mask_b[13]         = p_param.get("p_mask_13_b", 0)                 # [15:0] mask 13 (blue)
        self.mask_b[14]         = p_param.get("p_mask_14_b", 0)                 # [15:0] mask 14 (blue)
        self.mask_b[15]         = p_param.get("p_mask_15_b", 0)                 # [15:0] mask 15 (blue)
        self.mask_time          = p_param.get("p_tmask", 0)                     # [7:0] 1-mask maintenance time (*1/120s)        
        self.lfsr_seed          = p_param.get("p_lfsr_seed", 0)                 # [31:0] 32-bit lfsr seed
        # endregion
        
        # region emission_control
        self.cycle_length       = 2 ** (4 - p_param.get("p_cycle_length", 0))   # [1:0] cycle length (0: 16, 1: 8, 2: 4, 3: 2)
        self.cycle_count        = p_param.get("p_cycle_count", 0)               # [1:0] cycle count        
        self.off_time           = p_param.get("p_toff", 0)                      # [13:0] MPRA off time (*1/120s)        
        # endregion

    def run(self):
        
        sim_frame_range = 20
        
        o_data_r = np.zeros((sim_frame_range, self.v_resol, self.h_resol), dtype=np.uint16)
        o_data_g = np.zeros((sim_frame_range, self.v_resol, self.h_resol), dtype=np.uint16)
        o_data_b = np.zeros((sim_frame_range, self.v_resol, self.h_resol), dtype=np.uint16)        
        
        lfsr_temp = lfsr.LFSR_32bit(self.lfsr_seed) # create LFSR instance
        seed_temp = self.lfsr_seed
        lfsr_output = 0
        
        frame_cnt_emission = 0
        frame_cnt_lfsr = 0
        
        for frame in range(0, sim_frame_range):
                        
            # region ip on/off check
            if self.mpra_bypass == 1 or self.mpra_en == 0: # mpra off
                o_data_r[frame, :, :] = self.i_data_r
                o_data_g[frame, :, :] = self.i_data_g
                o_data_b[frame, :, :] = self.i_data_b
                continue
            # else: mpra enable
            # endregion
            
            # region emission control
            is_emission, frame_cnt_emission = self.emission_control(frame_cnt_emission) # frame_cnt update
            if not is_emission:                                                         # mpra off
                o_data_r[frame, :, :] = self.i_data_r
                o_data_g[frame, :, :] = self.i_data_g
                o_data_b[frame, :, :] = self.i_data_b
                frame_cnt_lfsr = 0                                                      # lfsr frame counter reset  
                continue
            # else: mpra on
            # endregion
            
            for v_pos in range(0, self.v_resol):
                for h_pos in range(0, self.h_resol):
                    
                    i_data_r_temp = self.i_data_r[v_pos, h_pos]
                    i_data_g_temp = self.i_data_g[v_pos, h_pos]
                    i_data_b_temp = self.i_data_b[v_pos, h_pos]
                    
                    o_data_r_temp = i_data_r_temp
                    o_data_g_temp = i_data_g_temp
                    o_data_b_temp = i_data_b_temp
                    
                    mask_idx_v = v_pos % 4
                    mask_idx_h = h_pos % 4
                    
                    if self.lfsr_option == 0 or self.lfsr_option == 3:                  # off or toggle per 1-frame
                        pass                                                            # lfsr off during 1-frame
                    elif self.lfsr_option == 1:                                         # toggle per 4x1
                        if mask_idx_h == 0:
                            lfsr_output = lfsr_temp.pick_number(self.cycle_length)
                    elif self.lfsr_option == 2:                                         # toggle per 4x4
                        if h_pos == 0:                                                  # lfsrt reset or toggle at the first pixel of each h-line
                            if mask_idx_v == 0:
                                seed_temp = lfsr_temp.get_state()                       # save the previous seed
                                lfsr_output = lfsr_temp.pick_number(self.cycle_length)  # toggle and save the lfsr output
                            else:
                                lfsr_temp.reset(seed_temp)                              # reset lfsr with the previous seed
                        elif mask_idx_h == 0:
                            lfsr_output =  lfsr_temp.pick_number(self.cycle_length)
                    else:
                        raise ValueError("Invalid lfst_option value.")
                    
                    mask_r_temp = self.mask_r[(lfsr_output + frame_cnt_lfsr) % self.cycle_length]
                    mask_g_temp = self.mask_g[(lfsr_output + frame_cnt_lfsr) % self.cycle_length]
                    mask_b_temp = self.mask_b[(lfsr_output + frame_cnt_lfsr) % self.cycle_length]
                    
                    if self.spatiotemporal_dithering(mask_r_temp, mask_idx_v, mask_idx_h):
                        o_data_r_temp =self.black_voltage_control(i_data_r_temp, self.black_vcode_th_r, self.target_vcode_r,
                                                               self.vtop_r_ref, self.vtop_r_dbv, self.vbot_r_ref, self.vbot_r_dbv)
                    
                    if self.spatiotemporal_dithering(mask_g_temp, mask_idx_v, mask_idx_h):
                        o_data_g_temp =self.black_voltage_control(i_data_g_temp, self.black_vol_th_g, self.target_vol_g,
                                                               self.vtop_g_ref, self.vtop_g_dbv, self.vbot_g_ref, self.vbot_g_dbv)
                    
                    if self.spatiotemporal_dithering(mask_b_temp, mask_idx_v, mask_idx_h):
                        o_data_b_temp =self.black_voltage_control(i_data_b_temp, self.black_vol_th_b, self.target_vol_b,
                                                               self.vtop_b_ref, self.vtop_b_dbv, self.vbot_b_ref, self.vbot_b_dbv)
                        
                    o_data_r[frame, v_pos, h_pos] = o_data_r_temp
                    o_data_g[frame, v_pos, h_pos] = o_data_g_temp
                    o_data_b[frame, v_pos, h_pos] = o_data_b_temp                    
            # endregion
            
            frame_cnt_lfsr += 1                                                         # lfsr frame counter update
            
    def black_voltage_control(self, vol_input: int, black_vol_th:int, target_vol: int, vtop_ref: int, vtop_dbv: int, vbot_ref: int, vbot_dbv: int):
        """
        - Determine whether black voltage or not and convert it to the target voltage
        - Target voltage is variable depending on pgamma setting
        
        :param vol: input voltage
        :type vol: int
        :param black_vol_th: black voltage threshold
        :type black_vol_th: int
        :param target_vol: target voltage when input voltage is below threshold
        :type target_vol: int
        :param vtop_ref: vtop reference voltage
        :type vtop_ref: int
        :param vtop_dbv: vtop voltage of current DBV
        :type vtop_dbv: int
        :param vbot_ref: vbot reference voltage
        :type vbot_ref: int
        :param vbot_dbv: vbot voltage of current DBV
        :type vbot_dbv: int
        """
        
        vol_out = vol_input
        if vol_input < black_vol_th:
            vol_out = target_vol
        
        target_volt = (vtop_ref - vbot_ref) / (2047) * (vol_input) + vbot_ref           # target voltage(V) according to pgamma setting of reference DBV
        vol_out = round((target_volt - vbot_dbv) / (vtop_dbv - vbot_dbv) * (2047))      # Calculate voltage code according to pgamma setting of current DBV
        
        return vol_out

    def spatiotemporal_dithering(self, mask: np.uint16, v_idx: int, h_idx: int):
        """
        - During operation, apply spatial-temporal dithering using 4x4 mask (for each sub-pixel)
        - The 4x4 mask pattern example is as follows:
            0  8  2 10
            12 4 14  6
            3 11  1  9
            15 7 13  5
        
        :param self: Description
        :param mask: Description
        :type mask: np.uint16
        :param v_idx: Description
        :type v_idx: int
        :param h_idx: Description
        :type h_idx: int
        """
        
        idx = v_idx * 4 + h_idx
        mask_value = mask[idx]
        
        if mask_value >> idx & 1 == 1:
            return True
        else:
            return False
    
    def emission_control(self, frame_cnt: int):
        """
        - Control emission of MPRA based on frame count
        - Return True if MPRA is enabled, False otherwise        
        
        :param frame_cnt: frame count
        :type frame_cnt: int
        """
        
        self.on_time = self.mask_time * self.cycle_length * self.cycle_count # [13:0] MPRA on time (*1/120s)
        
        if self.on_time >= 0x3FFF:
            raise ValueError("calculated on_time exceeds maximum value.")
        
        duty_cycle_length = self.on_time + self.off_time
        current_frame = frame_cnt % duty_cycle_length
        
        if current_frame >= self.off_time:
            frame_cnt = (frame_cnt + 1) % duty_cycle_length
            return True, frame_cnt
        elif current_frame < self.off_time:
            frame_cnt = (frame_cnt + 1) % duty_cycle_length
            return False, frame_cnt

if __name__ == "__main__":
    pass