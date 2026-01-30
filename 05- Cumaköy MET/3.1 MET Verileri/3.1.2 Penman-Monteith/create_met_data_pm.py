# -*- coding: utf-8 -*-
"""
İhsaniye Havzası - FAO-56 Penman-Monteith PET Hesaplama
========================================================
2004-2017 dönemi için aylık meteoroloji verileri
Tek grid noktası kullanılarak (havza içinde grid yok, en yakın grid)

FAO-56 Penman-Monteith Formülü:
ET0 = [0.408 * Δ * (Rn - G) + γ * (900/(T+273)) * u2 * (es - ea)] / [Δ + γ * (1 + 0.34 * u2)]

Parametreler:
- Rn: Net radyasyon (MJ/m²/gün)
- G: Toprak ısı akısı (MJ/m²/gün) - aylık için ihmal edilebilir
- T: Ortalama sıcaklık (°C)
- u2: 2m yükseklikte rüzgar hızı (m/s)
- es: Doygun buhar basıncı (kPa)
- ea: Gerçek buhar basıncı (kPa)
- Δ: Buhar basıncı eğrisi eğimi (kPa/°C)
- γ: Psikrometrik sabiti (kPa/°C)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("İHSANİYE HAVZASI - FAO-56 PENMAN-MONTEITH PET HESAPLAMA")
print("=" * 80)

# Dosya yolları
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent.parent  # mounthly_modeling_ihsaniye

# NetCDF dosyası
nc_file = project_root / "temp_data.nc"

if not nc_file.exists():
    print(f"\n[HATA] NetCDF dosyasi bulunamadi: {nc_file}")
    print("Lütfen önce extract_met_data.py dosyasını çalıştırın.")
    exit(1)

# Grid noktası bilgileri
SELECTED_LAT = 40.60
SELECTED_LON = 29.60
HAVZA_LAT = 40.65  # Havza merkezi enlemi

print(f"\nSeçilen Grid Noktası: {SELECTED_LAT}°N, {SELECTED_LON}°E")
print(f"Havza Merkezi Enlemi: {HAVZA_LAT}°N")

# ============================================================================
# FAO-56 PENMAN-MONTEITH FONKSIYONLARI
# ============================================================================

def saturation_vapor_pressure(T):
    """
    Doygun buhar basıncı (es) hesaplama - Tetens formülü
    T: Sıcaklık (°C)
    Dönüş: es (kPa)
    """
    return 0.6108 * np.exp((17.27 * T) / (T + 237.3))

def actual_vapor_pressure_from_dewpoint(Td):
    """
    Gerçek buhar basıncı (ea) - çiğ noktası sıcaklığından
    Td: Çiğ noktası sıcaklığı (°C)
    Dönüş: ea (kPa)
    """
    return 0.6108 * np.exp((17.27 * Td) / (Td + 237.3))

def slope_vapor_pressure_curve(T):
    """
    Buhar basıncı eğrisi eğimi (Δ)
    T: Sıcaklık (°C)
    Dönüş: Δ (kPa/°C)
    """
    es = saturation_vapor_pressure(T)
    return (4098 * es) / ((T + 237.3) ** 2)

def psychrometric_constant(P):
    """
    Psikrometrik sabiti (γ)
    P: Atmosferik basınç (kPa)
    Dönüş: γ (kPa/°C)
    """
    return 0.000665 * P

def wind_speed_2m(u10):
    """
    10m rüzgar hızını 2m'ye dönüştür
    u10: 10m rüzgar hızı (m/s)
    Dönüş: u2 (m/s)
    """
    # Logaritmik rüzgar profili: u2 = u10 * (ln(2/z0) / ln(10/z0))
    # z0 = 0.03m (çim için)
    return u10 * (np.log(2/0.03) / np.log(10/0.03))

def extraterrestrial_radiation(lat, doy):
    """
    Ekstraterrestrial radyasyon (Ra) hesaplama
    lat: Enlem (derece)
    doy: Yılın günü
    Dönüş: Ra (MJ/m²/gün)
    """
    lat_rad = np.radians(lat)
    
    # Göreceli Dünya-Güneş mesafesi
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    
    # Güneş deklinasyonu
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    
    # Gün batımı saat açısı
    tan_product = -np.tan(lat_rad) * np.tan(delta)
    tan_product = np.clip(tan_product, -1, 1)
    ws = np.arccos(tan_product)
    
    # Ra hesapla
    Gsc = 0.082  # Güneş sabiti (MJ/m²/min)
    Ra = (24 * 60 / np.pi) * Gsc * dr * (
        ws * np.sin(lat_rad) * np.sin(delta) + 
        np.cos(lat_rad) * np.cos(delta) * np.sin(ws)
    )
    
    return Ra

def calculate_pet_penman_monteith(T_mean, T_max, T_min, T_dew, u10, P_kPa, Rs, lat, doy):
    """
    FAO-56 Penman-Monteith PET hesaplama
    
    Parametreler:
    T_mean: Ortalama sıcaklık (°C)
    T_max: Maksimum sıcaklık (°C)
    T_min: Minimum sıcaklık (°C)
    T_dew: Çiğ noktası sıcaklığı (°C)
    u10: 10m rüzgar hızı (m/s)
    P_kPa: Atmosferik basınç (kPa)
    Rs: Gelen kısa dalga radyasyonu (MJ/m²/gün)
    lat: Enlem (derece)
    doy: Yılın günü
    
    Dönüş: ET0 (mm/gün)
    """
    if pd.isna(T_mean) or pd.isna(T_dew) or pd.isna(u10):
        return np.nan
    
    # 2m rüzgar hızı
    u2 = wind_speed_2m(u10)
    
    # Buhar basınçları
    es = (saturation_vapor_pressure(T_max) + saturation_vapor_pressure(T_min)) / 2
    ea = actual_vapor_pressure_from_dewpoint(T_dew)
    
    # Buhar basıncı açığı
    vpd = es - ea
    if vpd < 0:
        vpd = 0
    
    # Eğim ve psikrometrik sabiti
    delta = slope_vapor_pressure_curve(T_mean)
    gamma = psychrometric_constant(P_kPa)
    
    # Ekstraterrestrial radyasyon
    Ra = extraterrestrial_radiation(lat, doy)
    
    # ERA5'ten gelen Rs zaten net solar radiation (Rns)
    Rns = Rs
    
    # Açık gökyüzü radyasyonu
    Rs_incoming = Rns / 0.77  # albedo = 0.23 için ters dönüşüm
    Rso = 0.75 * Ra
    
    # Net uzun dalga radyasyonu (FAO-56 formülü)
    sigma = 4.903e-9
    
    # Rs/Rso oranı (bulutluluk faktörü)
    if Rso > 0:
        Rs_Rso = min(Rs_incoming / Rso, 1.0)
    else:
        Rs_Rso = 0.5
    
    # Net uzun dalga radyasyonu
    Rnl = sigma * (((T_max + 273.16)**4 + (T_min + 273.16)**4) / 2) * \
          (0.34 - 0.14 * np.sqrt(max(0, ea))) * (1.35 * Rs_Rso - 0.35)
    
    # Net radyasyon (Rn = Rns - Rnl)
    Rn = Rns - Rnl
    
    # Toprak ısı akısı (aylık için ihmal edilebilir)
    G = 0
    
    # FAO-56 Penman-Monteith formülü
    numerator = 0.408 * delta * (Rn - G) + gamma * (900 / (T_mean + 273)) * u2 * vpd
    denominator = delta + gamma * (1 + 0.34 * u2)
    
    ET0 = numerator / denominator
    
    return max(0, ET0)

# ============================================================================
# NETCDF OKUMA
# ============================================================================

print("\n" + "=" * 80)
print("NETCDF DOSYASI OKUNUYOR")
print("=" * 80)

import h5py

with h5py.File(str(nc_file), 'r') as h5:
    lat_arr = h5['latitude'][:]
    lon_arr = h5['longitude'][:]
    valid_time = h5['valid_time'][:]
    
    print(f"Zaman adimi sayisi: {len(valid_time)}")
    
    dates = [datetime.utcfromtimestamp(t) for t in valid_time]
    print(f"Tarih araligi: {dates[0].strftime('%Y-%m')} - {dates[-1].strftime('%Y-%m')}")
    
    # Grid indeksini bul
    lat_idx = np.argmin(np.abs(lat_arr - SELECTED_LAT))
    lon_idx = np.argmin(np.abs(lon_arr - SELECTED_LON))
    
    print(f"Grid indeksi: lat={lat_idx}, lon={lon_idx}")
    print(f"Gerçek koordinat: {lat_arr[lat_idx]:.2f}°N, {lon_arr[lon_idx]:.2f}°E")
    
    print("\nDegiskenler okunuyor...")
    
    t2m = h5['t2m'][:, lat_idx, lon_idx]
    tp = h5['tp'][:, lat_idx, lon_idx]
    d2m = h5['d2m'][:, lat_idx, lon_idx]
    u10 = h5['u10'][:, lat_idx, lon_idx]
    v10 = h5['v10'][:, lat_idx, lon_idx]
    sp = h5['sp'][:, lat_idx, lon_idx]
    ssr = h5['ssr'][:, lat_idx, lon_idx]

# ============================================================================
# VERİ İŞLEME VE PET HESAPLAMA
# ============================================================================

print("\n" + "=" * 80)
print("VERİ İŞLEME VE PET HESAPLAMA (PENMAN-MONTEITH)")
print("=" * 80)

results = []

for t_idx, date in enumerate(dates):
    # 2004-2017 filtresi
    if date.year < 2004 or date.year > 2017:
        continue
    
    # Birim dönüşümleri
    temp_c = t2m[t_idx] - 273.15
    dewpoint_c = d2m[t_idx] - 273.15
    pressure_kPa = sp[t_idx] / 1000  # Pa -> kPa
    wind_speed = np.sqrt(u10[t_idx]**2 + v10[t_idx]**2)
    
    # Ay gün sayısı
    days_in_month = pd.Period(date, freq='M').days_in_month
    
    # Yağış: ERA5 monthly averaged'da tp günlük ortalama m olarak saklanıyor
    precip_mm = tp[t_idx] * 1000 * days_in_month  # m/gün -> mm/ay
    
    # Radyasyon: J/m² -> MJ/m²/gün
    radiation_mj_day = ssr[t_idx] / 1e6
    
    # Sıcaklık max/min tahmini (aylık veri için)
    temp_max = temp_c + 5
    temp_min = temp_c - 5
    
    # Yılın günü (ayın ortası)
    doy = date.timetuple().tm_yday + 15
    
    # Penman-Monteith PET (günlük)
    pet_day = calculate_pet_penman_monteith(
        T_mean=temp_c,
        T_max=temp_max,
        T_min=temp_min,
        T_dew=dewpoint_c,
        u10=wind_speed,
        P_kPa=pressure_kPa,
        Rs=radiation_mj_day,
        lat=HAVZA_LAT,
        doy=doy
    )
    
    # Aylık PET
    pet_monthly = pet_day * days_in_month
    
    results.append({
        'Tarih': date,
        'Yil': date.year,
        'Ay': date.month,
        'Sicaklik_C': temp_c,
        'Yagis_mm': precip_mm,
        'Cig_Noktasi_C': dewpoint_c,
        'Ruzgar_m_s': wind_speed,
        'Basinc_kPa': pressure_kPa,
        'Radyasyon_MJ_m2_gun': radiation_mj_day,
        'PET_mm_gun': pet_day,
        'PET_mm': pet_monthly
    })

havza_df = pd.DataFrame(results)

print(f"Toplam {len(havza_df)} aylik veri olusturuldu")
print(f"Tarih araligi: {havza_df['Tarih'].min().strftime('%Y-%m')} - {havza_df['Tarih'].max().strftime('%Y-%m')}")
print(f"Ortalama PET: {havza_df['PET_mm'].mean():.2f} mm/ay")
print(f"Toplam Yillik Ortalama PET: {havza_df.groupby('Yil')['PET_mm'].sum().mean():.2f} mm/yil")

# Çıktı DataFrame
output_df = havza_df[['Tarih', 'Yil', 'Ay', 'Yagis_mm', 'Sicaklik_C', 'PET_mm', 
                      'Cig_Noktasi_C', 'Ruzgar_m_s', 'Basinc_kPa', 'Radyasyon_MJ_m2_gun']].copy()

output_df.columns = ['Tarih', 'Yıl', 'Ay', 'Yağış (mm/ay)', 'Sıcaklık (°C)', 'PET (mm/ay)',
                     'Çiğ Noktası (°C)', 'Rüzgar (m/s)', 'Basınç (kPa)', 'Radyasyon (MJ/m²/gün)']

# Excel kaydet
output_file = script_dir / "Ihsaniye_MET_Penman_Monteith.xlsx"

print("\n" + "=" * 80)
print("EXCEL DOSYASI OLUSTURULUYOR")
print("=" * 80)

with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    # Aylık veri
    output_df.to_excel(writer, sheet_name='Aylik_Veri', index=False)
    
    # Yıllık pivot - Yağış
    ay_isimleri = {1: 'Ocak', 2: 'Şubat', 3: 'Mart', 4: 'Nisan', 5: 'Mayıs', 6: 'Haziran',
                   7: 'Temmuz', 8: 'Ağustos', 9: 'Eylül', 10: 'Ekim', 11: 'Kasım', 12: 'Aralık'}
    
    pivot_precip = havza_df.pivot_table(index='Yil', columns='Ay', values='Yagis_mm', aggfunc='first')
    pivot_precip.columns = [ay_isimleri[c] for c in pivot_precip.columns]
    pivot_precip = pivot_precip.reset_index().rename(columns={'Yil': 'Yıl'})
    pivot_precip.to_excel(writer, sheet_name='Yagis_mm_ay', index=False)
    
    # Yıllık pivot - PET
    pivot_pet = havza_df.pivot_table(index='Yil', columns='Ay', values='PET_mm', aggfunc='first')
    pivot_pet.columns = [ay_isimleri[c] for c in pivot_pet.columns]
    pivot_pet = pivot_pet.reset_index().rename(columns={'Yil': 'Yıl'})
    pivot_pet.to_excel(writer, sheet_name='PET_mm_ay', index=False)
    
    # Yıllık pivot - Sıcaklık
    pivot_temp = havza_df.pivot_table(index='Yil', columns='Ay', values='Sicaklik_C', aggfunc='first')
    pivot_temp.columns = [ay_isimleri[c] for c in pivot_temp.columns]
    pivot_temp = pivot_temp.reset_index().rename(columns={'Yil': 'Yıl'})
    pivot_temp.to_excel(writer, sheet_name='Sicaklik_C', index=False)
    
    # Yıllık özet
    yearly_summary = havza_df.groupby('Yil').agg({
        'Yagis_mm': 'sum',
        'Sicaklik_C': 'mean',
        'PET_mm': 'sum',
        'Ruzgar_m_s': 'mean'
    }).reset_index()
    
    yearly_summary.columns = ['Yıl', 'Toplam Yağış (mm)', 
                              'Ortalama Sıcaklık (°C)', 
                              'Toplam PET (mm)',
                              'Ortalama Rüzgar (m/s)']
    
    yearly_summary.to_excel(writer, sheet_name='Yillik_Ozet', index=False)
    
    # Metadata
    metadata = pd.DataFrame({
        'Parametre': ['Havza', 'Grid Noktası Enlemi', 'Grid Noktası Boylamı',
                     'Veri Kaynağı', 'Veri Başlangıç', 'Veri Bitiş', 
                     'Toplam Ay Sayısı', 'Çözünürlük', 'PET Metodu', 'Oluşturma Tarihi'],
        'Değer': ['İhsaniye', f'{SELECTED_LAT}°N', f'{SELECTED_LON}°E',
                 'ERA5 Reanalysis (0.1° x 0.1°)',
                 output_df['Tarih'].min().strftime('%Y-%m'),
                 output_df['Tarih'].max().strftime('%Y-%m'),
                 len(output_df), '0.1° x 0.1° (~11 km)',
                 'FAO-56 Penman-Monteith',
                 datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
    })
    
    metadata.to_excel(writer, sheet_name='Metadata', index=False)

print(f"Excel dosyasi kaydedildi: {output_file.name}")

print("\n" + "=" * 80)
print("TAMAMLANDI!")
print("=" * 80)
print(f"\nOlusturulan dosya: {output_file}")
print("\nSayfalar:")
print("  - Aylik_Veri: 2004-2017 aylık veriler")
print("  - Yagis_mm_ay: Aylık yağış pivot tablosu")
print("  - PET_mm_ay: Aylık PET pivot tablosu")
print("  - Sicaklik_C: Aylık sıcaklık pivot tablosu")
print("  - Yillik_Ozet: Yıllık toplam/ortalamalar")
print("  - Metadata: Veri bilgileri")
print("\nPET Hesaplama Yöntemi: FAO-56 Penman-Monteith")
print("Formül: ET0 = [0.408*Δ*(Rn-G) + γ*(900/(T+273))*u2*(es-ea)] / [Δ + γ*(1+0.34*u2)]")
print("=" * 80)
