clear
path='/Users/weiguoguang/Desktop/GeoBIT_v1/Non_planar_fault_inversion/run_synthetic_case_a_nonplanr_souce_discarding_slip_Nepal_EQ';
data_t047_filename='T047_data_LON_LAT.txt';
data_t048_filename='T048_data_LON_LAT.txt';
data_t157_filename='T157_data_LON_LAT.txt';
data_gnss_filename='GNSSdisp_clear.txt';

data_t047=textread(fullfile(path,data_t047_filename));
data_t048=textread(fullfile(path,data_t048_filename));
data_t157=textread(fullfile(path,data_t157_filename));
data_gnss=textread(fullfile(path,data_gnss_filename));


Gcom = textread('G_com.txt');
m_solu = textread('m_solution.txt');
d_com = textread('d_com.txt');

% t047:354 points
% t048:786 points
% t157:326 points
% gnss:12 stations

