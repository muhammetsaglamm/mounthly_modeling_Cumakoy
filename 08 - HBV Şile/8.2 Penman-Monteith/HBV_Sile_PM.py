# -*- coding: utf-8 -*-
"""
@author: Modified for Şile (Ovacık) Havzası
HBV_Lab - FAO-56 Penman-Monteith PET Yöntemi
ERA5 küresel veri seti kullanılarak HBV model kalibrasyonu ve validasyonu
Tarih: 29 Ocak 2026

KONFİGÜRASYON:
- Warmup: 6 ay (2009-01 -> 2009-06)
- Kalibrasyon: 4.5 yıl (2009-07 -> 2013-12)
- Validasyon: 4 yıl (2014-01 -> 2017-12)
- Veri: ERA5 küresel veri seti (Penman-Monteith PET)
- İterasyon: 500,000
"""

from HBV_Lab import HBVModel
import pandas as pd
import matplotlib.pyplot as plt
import json
import os
import sys

# plot_results modülünü import et (varsa)
script_dir = os.path.dirname(os.path.abspath(__file__))
try:
    import plot_results
    HAS_PLOT_RESULTS = True
except ImportError:
    HAS_PLOT_RESULTS = False
    print("plot_results modülü bulunamadı, sadece standart grafikler oluşturulacak.")

def HBV_cal_val(file, sheet, warmup_end, cal_start, cal_end, val_start, val_end):
    """
    Şile (Ovacık) Havzası için HBV kalibrasyonu ve validasyonu
    FAO-56 Penman-Monteith PET yöntemi kullanılmaktadır.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, 'data', f'{file}.xlsx')
    data = pd.read_excel(data_path, sheet_name=sheet)

    # KALIBRASYON
    model_cal = HBVModel()

    model_cal.load_data(data=data,
                        date_column='Tarih_f',
                        precip_column='P_orijinal (mm/ay)',
                        temp_column='T',
                        pet_column='PET',
                        obs_q_column='Q (mm/ay)',
                        date_format='%Y%m%d',
                        start_date=cal_start,
                        warmup_end=warmup_end,
                        end_date=cal_end)

    # Şile (Ovacık) Havzasına Özgü HBV Parametreleri
    # 14.46 km², nemli kıyı iklimi, Karadeniz etkisi, küçük/hızlı yanıtlı havza
    custom_params = {
        'snow': {
            'TT':    {'min': -1.00000, 'max': 2.00000, 'default': 0.0},
            'CFMAX': {'min': 1.00000,  'max': 5.00000, 'default': 3.5},
            'SFCF':  {'min': 0.40000,  'max': 1.30000, 'default': 1.0},
            'CFR':   {'min': 0.00000,  'max': 0.10000, 'default': 0.05},
            'CWH':   {'min': 0.00000,  'max': 0.20000, 'default': 0.1}
        },
        'soil': {
            'FC':   {'min': 100.00000, 'max': 400.00000, 'default': 250.0},
            'LP':   {'min': 0.50000,   'max': 1.00000,   'default': 0.7},
            'BETA': {'min': 1.00000,   'max': 6.00000,   'default': 2.0}
        },
        'response': {
            'K0':   {'min': 0.05000,   'max': 0.99000,  'default': 0.1},
            'K1':   {'min': 0.01000,   'max': 0.80000,  'default': 0.05},
            'K2':   {'min': 0.00100,   'max': 0.30000,  'default': 0.01},
            'UZL':  {'min': 1.00000,   'max': 40.00000, 'default': 20.0},
            'PERC': {'min': 0.001000,  'max': 15.00000, 'default': 1.0},
            'MAXBAS':{'min': 1, 'max': 4, 'default': 2}
        }
    }

    model_cal.set_parameters(custom_params)

    model_cal.set_initial_conditions(
        snowpack=0,
        liquid_water=0,
        soil_moisture=150,
        upper_storage=50,
        lower_storage=30
    )

    # 500,000 iterasyon
    results_cal = model_cal.calibrate(
        method='L-BFGS-B',
        objective='NSE',
        iterations=500000,
        verbose=True,
        plot_results=True
    )

    optimized_params = results_cal['parameters']
    performance_cal = results_cal['performance']

    # Sonuçları kaydet
    results_dir = os.path.join(script_dir, 'results')
    figures_dir = os.path.join(script_dir, 'figures')

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    model_cal.save_results(os.path.join(results_dir, f"{file}_{sheet}_calibration.csv"))
    model_cal.plot_results(output_file=os.path.join(figures_dir, f'{file}_{sheet}_calibration.png'), show_plots=False)

    if HAS_PLOT_RESULTS:
        plot_results.plot_results_r(model_cal, output_file=os.path.join(figures_dir, f'{file}_{sheet}_calibration.jpg'), show_plots=False)

    # VALIDASYON
    model_val = HBVModel()

    model_val.load_data(data=data,
                        date_column='Tarih_f',
                        precip_column='P_orijinal (mm/ay)',
                        temp_column='T',
                        pet_column='PET',
                        obs_q_column='Q (mm/ay)',
                        date_format='%Y%m%d',
                        start_date=val_start,
                        warmup_end=None,
                        end_date=val_end)

    model_val.set_parameters(model_cal.params)

    model_val.set_initial_conditions(
        snowpack=0,
        liquid_water=0,
        soil_moisture=150,
        upper_storage=50,
        lower_storage=30
    )

    results_val = model_val.run(verbose=False)
    performance_val = model_val.performance_metrics

    model_val.plot_results(output_file=os.path.join(figures_dir, f'{file}_{sheet}_validation.png'), show_plots=False)
    if HAS_PLOT_RESULTS:
        plot_results.plot_results_r(model_val, output_file=os.path.join(figures_dir, f'{file}_{sheet}_validation.jpg'), show_plots=False)
    model_val.save_results(output_file=os.path.join(results_dir, f'{file}_{sheet}_validation.csv'))

    return (optimized_params, performance_cal, performance_val)

# MAIN EXECUTION
if __name__ == "__main__":
    print("\n" + "#"*80)
    print("# HBV MODEL - PENMAN-MONTEITH PET")
    print("# Şile (Ovacık) Havzası - ERA5 Küresel Veri Seti")
    print("# Tarih: 29 Ocak 2026")
    print("#"*80 + "\n")

    file = "Sile_HBV_data_2026_01_29"

    # ŞİLE HAVZASI İÇİN PERİYOTLAR
    # Veri aralığı: 2009-01 -> 2017-12 (9 yıl)
    # Warmup: 6 ay (2009-01 -> 2009-06)
    # Kalibrasyon: 4.5 yıl (2009-07 -> 2013-12)
    # Validasyon: 4 yıl (2014-01 -> 2017-12)

    periods = {
        "Sile_PM": {
            "warmup_end": "20090701",   # 6 ay warmup (2009-01 -> 2009-06)
            "cal_start": "20090101",
            "cal_end": "20131201",      # 4.5 yıl kalibrasyon
            "val_start": "20140101",    # 4 yıl validasyon
            "val_end": "20171201",
            "description": "6 ay warmup, 4.5 yıl kal, 4 yıl val"
        }
    }

    Sile_HBV_PM = dict()

    for station, period_info in periods.items():
        print(f"\n{'='*80}")
        print(f"HAVZA: {station}")
        print(f"Periyot: {period_info['description']}")
        print(f"Warmup: {period_info['cal_start'][:4]}-{period_info['cal_start'][4:6]} -> {period_info['warmup_end'][:4]}-{period_info['warmup_end'][4:6]} (6 ay)")
        print(f"Cal:    {period_info['warmup_end'][:4]}-{period_info['warmup_end'][4:6]} -> {period_info['cal_end'][:4]}-{period_info['cal_end'][4:6]}")
        print(f"Val:    {period_info['val_start'][:4]}-{period_info['val_start'][4:6]} -> {period_info['val_end'][:4]}-{period_info['val_end'][4:6]}")
        print(f"Veri: ERA5 Küresel Veri Seti (Penman-Monteith PET)")
        print("="*80)

        params, cal, val = HBV_cal_val(
            file, station,
            period_info['warmup_end'],
            period_info['cal_start'],
            period_info['cal_end'],
            period_info['val_start'],
            period_info['val_end']
        )

        Sile_HBV_PM[station] = dict()
        Sile_HBV_PM[station]["params"] = params
        Sile_HBV_PM[station]["cal"] = cal
        Sile_HBV_PM[station]["val"] = val
        Sile_HBV_PM[station]["periods"] = period_info

    # Sonuçları kaydet
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, "Sile_HBV_PM.json")
    json_data = json.dumps(Sile_HBV_PM)
    with open(json_path, "w", encoding='utf-8') as f:
        f.write(json_data)

    print("\n" + "="*80)
    print("PENMAN-MONTEITH SONUÇLARI")
    print("="*80)

    for station in periods.keys():
        cal_nse = Sile_HBV_PM[station]["cal"]["NSE"]
        val_nse = Sile_HBV_PM[station]["val"]["NSE"]
        cal_pbias = Sile_HBV_PM[station]["cal"]["PBIAS"]
        val_pbias = Sile_HBV_PM[station]["val"]["PBIAS"]
        avg_nse = (cal_nse + val_nse) / 2

        print(f"\n{station}:")
        print(f"  CAL NSE:   {cal_nse:.4f}")
        print(f"  VAL NSE:   {val_nse:.4f}")
        print(f"  AVG NSE:   {avg_nse:.4f}")
        print(f"  CAL PBIAS: {cal_pbias:.2f}%")
        print(f"  VAL PBIAS: {val_pbias:.2f}%")

    print("\n" + "="*80)
    print("PENMAN-MONTEITH ÖZELLİKLERİ")
    print("="*80)
    print("- Veri: ERA5 Küresel Veri Seti")
    print("- PET Yöntemi: FAO-56 Penman-Monteith")
    print("- Grid Noktası: 29.6°E, 41.1°N")
    print("- AGİ: Ovacık (D02A157)")
    print("- Warmup: 6 ay (2009-01 -> 2009-06)")
    print("- Kalibrasyon: 4.5 yıl (2009-07 -> 2013-12)")
    print("- Validasyon: 4 yıl (2014-01 -> 2017-12)")
    print("- İterasyon: 500,000")
    print("- Optimizasyon: L-BFGS-B")
    print("- Objective: NSE")

    print("\n" + "="*80)
    print("ÇIKTILAR")
    print("="*80)
    print(f"- JSON: {json_path}")
    print("- CSV: results/*_calibration.csv, *_validation.csv")
    print("- Grafikler: figures/*_calibration.png, *_validation.png")

    print("\n" + "="*80)
    print("PENMAN-MONTEITH TAMAMLANDI - SONUÇLAR KAYDEDİLDİ")
    print("="*80)
