# -*- coding: utf-8 -*-
"""
@author: Modified for Cumaköy Havzası
HBV_Lab - FAO-56 Penman-Monteith PET Yöntemi
PARAMETRE BÖLGESELLEŞTİRMESİ (Parameter Regionalization)
Tarih: 29 Ocak 2026

YÖNTEM:
Donör havza (Şile/Ovacık) kalibre parametreleri → Hedef havza (Cumaköy) MET verisi
Kalibrasyon YAPILMAZ, sadece simülasyon çalıştırılır.

KONFİGÜRASYON:
- Donör: Şile (Ovacık) Havzası - Kalibre edilmiş parametreler
- Hedef: Cumaköy Havzası - ERA5 küresel veri seti (Penman-Monteith PET)
- Periyot 1 (Kal dönemi): 2009-01 -> 2013-12 (warmup: 6 ay)
- Periyot 2 (Val dönemi): 2014-01 -> 2017-12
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


def load_donor_params(donor_json_path, donor_key):
    """
    Donör havzanın kalibre edilmiş parametrelerini JSON dosyasından yükler.
    Parametre seti bütün olarak aktarılır (tek tek ortalama alınmaz).
    """
    with open(donor_json_path, 'r', encoding='utf-8') as f:
        donor_data = json.load(f)

    if donor_key not in donor_data:
        raise KeyError(f"'{donor_key}' donör havza anahtarı JSON dosyasında bulunamadı. "
                       f"Mevcut anahtarlar: {list(donor_data.keys())}")

    return donor_data[donor_key]["params"]


def HBV_simulate(file, sheet, donor_params, warmup_end, start_date, end_date, period_name):
    """
    Cumaköy Havzası için HBV simülasyonu
    Donör (Şile) kalibre parametreleri + Cumaköy MET verisi kullanılır.
    Kalibrasyon YAPILMAZ.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, 'data', f'{file}.xlsx')
    data = pd.read_excel(data_path, sheet_name=sheet)

    model = HBVModel()

    model.load_data(data=data,
                    date_column='Tarih_f',
                    precip_column='P_orijinal (mm/ay)',
                    temp_column='T',
                    pet_column='PET',
                    obs_q_column='Q (mm/ay)',
                    date_format='%Y%m%d',
                    start_date=start_date,
                    warmup_end=warmup_end,
                    end_date=end_date)

    # Donör havzadan transfer edilen parametreler (bütün olarak)
    model.set_parameters(donor_params)

    model.set_initial_conditions(
        snowpack=0,
        liquid_water=0,
        soil_moisture=150,
        upper_storage=50,
        lower_storage=30
    )

    # Simülasyon (kalibrasyon DEĞİL)
    results = model.run(verbose=True)
    performance = model.performance_metrics

    # Sonuçları kaydet
    results_dir = os.path.join(script_dir, 'results')
    figures_dir = os.path.join(script_dir, 'figures')

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    model.save_results(os.path.join(results_dir, f"{file}_{sheet}_{period_name}.csv"))
    model.plot_results(output_file=os.path.join(figures_dir, f'{file}_{sheet}_{period_name}.png'), show_plots=False)

    if HAS_PLOT_RESULTS:
        plot_results.plot_results_r(model, output_file=os.path.join(figures_dir, f'{file}_{sheet}_{period_name}.jpg'), show_plots=False)

    return performance


# MAIN EXECUTION
if __name__ == "__main__":
    print("\n" + "#"*80)
    print("# HBV MODEL - PARAMETRE BÖLGESELLEŞTİRMESİ")
    print("# Donör: Şile (Ovacık) Havzası - Kalibre Parametreler")
    print("# Hedef: Cumaköy Havzası - Cumaköy MET Verisi")
    print("# PET Yöntemi: FAO-56 Penman-Monteith")
    print("# Tarih: 29 Ocak 2026")
    print("#"*80 + "\n")

    # DONÖR PARAMETRELER - Şile kalibre sonuçlarından
    script_dir = os.path.dirname(os.path.abspath(__file__))
    donor_json = os.path.join(script_dir, '..', '..', '08 - HBV Şile',
                              '8.2 Penman-Monteith', 'Sile_HBV_PM.json')
    donor_json = os.path.normpath(donor_json)

    print(f"Donör parametre dosyası: {donor_json}")

    if not os.path.exists(donor_json):
        print(f"HATA: Donör parametre dosyası bulunamadı: {donor_json}")
        print("Önce Şile HBV kalibrasyonunu çalıştırın!")
        sys.exit(1)

    donor_params = load_donor_params(donor_json, "Sile_PM")
    print("Donör (Şile PM) kalibre parametreleri yüklendi.")

    # Kalibre edilmiş parametre değerlerini göster
    print("\nTransfer edilen parametre değerleri:")
    for group_name, group_params in donor_params.items():
        for param_name, param_vals in group_params.items():
            print(f"  {group_name}.{param_name}: {param_vals['default']:.6f}")

    file = "Cumakoy_HBV_data_2026_01_29"

    # PERİYOTLAR (Şile ile aynı periyotlar, karşılaştırma için)
    periods = {
        "calibration": {
            "warmup_end": "20090701",
            "start_date": "20090101",
            "end_date": "20131201",
            "description": "Kalibrasyon dönemi simülasyonu (6 ay warmup + 4.5 yıl)"
        },
        "validation": {
            "warmup_end": None,
            "start_date": "20140101",
            "end_date": "20171201",
            "description": "Validasyon dönemi simülasyonu (4 yıl)"
        }
    }

    Cumakoy_HBV_PM = dict()

    for period_name, period_info in periods.items():
        print(f"\n{'='*80}")
        print(f"PERİYOT: {period_name}")
        print(f"Açıklama: {period_info['description']}")
        print(f"Başlangıç: {period_info['start_date']}")
        print(f"Bitiş:     {period_info['end_date']}")
        print(f"Yöntem: Donör parametre transferi (kalibrasyon YOK)")
        print("="*80)

        performance = HBV_simulate(
            file, "Cumakoy_PM",
            donor_params,
            period_info['warmup_end'],
            period_info['start_date'],
            period_info['end_date'],
            period_name
        )

        Cumakoy_HBV_PM[period_name] = dict()
        Cumakoy_HBV_PM[period_name]["performance"] = performance
        Cumakoy_HBV_PM[period_name]["period"] = period_info
        Cumakoy_HBV_PM[period_name]["donor"] = "Sile_PM"
        Cumakoy_HBV_PM[period_name]["donor_params"] = donor_params

    # Sonuçları kaydet
    json_path = os.path.join(script_dir, "Cumakoy_HBV_PM.json")
    json_data = json.dumps(Cumakoy_HBV_PM)
    with open(json_path, "w", encoding='utf-8') as f:
        f.write(json_data)

    print("\n" + "="*80)
    print("PARAMETRE BÖLGESELLEŞTİRMESİ SONUÇLARI - PENMAN-MONTEITH")
    print("="*80)

    for period_name in periods.keys():
        perf = Cumakoy_HBV_PM[period_name]["performance"]
        print(f"\n{period_name}:")
        print(f"  NSE:   {perf['NSE']:.4f}")
        print(f"  KGE:   {perf['KGE']:.4f}")
        print(f"  PBIAS: {perf['PBIAS']:.2f}%")
        print(f"  RMSE:  {perf['RMSE']:.4f}")
        print(f"  r:     {perf['r']:.4f}")

    print("\n" + "="*80)
    print("YÖNTEM ÖZELLİKLERİ")
    print("="*80)
    print("- Yaklaşım: Parametre Bölgeselleştirmesi (Parameter Regionalization)")
    print("- Donör Havza: Şile (Ovacık) - D02A157")
    print("- Hedef Havza: Cumaköy")
    print("- MET Verisi: Cumaköy ERA5 Küresel Veri Seti")
    print("- PET Yöntemi: FAO-56 Penman-Monteith")
    print("- Grid Noktası: 29.6°E, 40.9°N (Cumaköy)")
    print("- AGİ: Ovacık (D02A157)")
    print("- Kalibrasyon: YAPILMADI (donör parametre transferi)")

    print("\n" + "="*80)
    print("ÇIKTILAR")
    print("="*80)
    print(f"- JSON: {json_path}")
    print("- CSV: results/*_calibration.csv, *_validation.csv")
    print("- Grafikler: figures/*_calibration.png, *_validation.png")

    print("\n" + "="*80)
    print("TAMAMLANDI - SONUÇLAR KAYDEDİLDİ")
    print("="*80)
