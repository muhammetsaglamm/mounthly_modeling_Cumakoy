# -*- coding: utf-8 -*-
"""
İhsaniye Havzası - Hargreaves-Samani PET Hesaplama
===================================================
2004-2017 dönemi için aylık meteoroloji verileri
Tek grid noktası kullanılarak (havza içinde grid yok, en yakın grid)

Hargreaves-Samani Formülü:
PET = 0.0023 * Ra * (T + 17.8) * sqrt(Tmax - Tmin)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("İHSANİYE HAVZASI - HARGREAVES-SAMANI PET HESAPLAMA")
print("=" * 80)

# Dosya yolları
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent.parent.parent  # mounthly_modeling_ihsaniye

# NetCDF dosyası (temp_data.nc kullanıyoruz - Türkçe karakter sorunu için)
nc_file = project_root / "temp_data.nc"

if not nc_file.exists():
    print(f"\n[HATA] NetCDF dosyasi bulunamadi: {nc_file}")
    print("Lütfen önce extract_met_data.py dosyasını çalıştırın.")
    exit(1)

# Grid noktası bilgileri (extract_met_data.py'den)
SELECTED_LAT = 40.60
SELECTED_LON = 29.60
HAVZA_LAT = 40.65  # Havza merkezi enlemi (PET hesabı için)

print(f"\nSeçilen Grid Noktası: {SELECTED_LAT}°N, {SELECTED_LON}°E")
print(f"Havza Merkezi Enlemi: {HAVZA_LAT}°N")

# Hargreaves-Samani PET hesaplama
def calculate_pet_hargreaves(temp_mean, temp_max, temp_min, lat, doy):
    """
    Hargreaves-Samani PET hesaplama formülü
    PET = 0.0023 * Ra * (T + 17.8) * sqrt(Tmax - Tmin)
    
    Parametreler:
    temp_mean: Ortalama sıcaklık (°C)
    temp_max: Maksimum sıcaklık (°C)
    temp_min: Minimum sıcaklık (°C)
    lat: Enlem (derece)
    doy: Yılın günü
    
    Dönüş: PET (mm/gün)
    """
    if pd.isna(temp_mean) or pd.isna(temp_max) or pd.isna(temp_min):
        return np.nan
    
    lat_rad = np.radians(lat)
    
    # Göreceli Dünya-Güneş mesafesi
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    
    # Güneş deklinasyonu
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    
    # Gün batımı saat açısı
    tan_product = -np.tan(lat_rad) * np.tan(delta)
    tan_product = np.clip(tan_product, -1, 1)
    ws = np.arccos(tan_product)
    
    # Ekstraterrestrial radyasyon (Ra) - MJ/m²/gün
    Gsc = 0.082  # Güneş sabiti
    Ra = (24 * 60 / np.pi) * Gsc * dr * (
        ws * np.sin(lat_rad) * np.sin(delta) + 
        np.cos(lat_rad) * np.cos(delta) * np.sin(ws)
    )
    
    # Sıcaklık farkı
    temp_range = max(0, temp_max - temp_min)
    
    # Hargreaves-Samani formülü
    pet = 0.0023 * Ra * (temp_mean + 17.8) * np.sqrt(temp_range)
    
    return max(0, pet)

# NetCDF dosyasını oku
print("\n" + "=" * 80)
print("NETCDF DOSYASI OKUNUYOR")
print("=" * 80)

import h5py

with h5py.File(str(nc_file), 'r') as h5:
    lat_arr = h5['latitude'][:]
    lon_arr = h5['longitude'][:]
    valid_time = h5['valid_time'][:]
    
    print(f"Zaman adimi sayisi: {len(valid_time)}")
    
    # Tarihleri oluştur
    dates = [datetime.utcfromtimestamp(t) for t in valid_time]
    print(f"Tarih araligi: {dates[0].strftime('%Y-%m')} - {dates[-1].strftime('%Y-%m')}")
    
    # Grid indeksini bul
    lat_idx = np.argmin(np.abs(lat_arr - SELECTED_LAT))
    lon_idx = np.argmin(np.abs(lon_arr - SELECTED_LON))
    
    print(f"Grid indeksi: lat={lat_idx}, lon={lon_idx}")
    print(f"Gerçek koordinat: {lat_arr[lat_idx]:.2f}°N, {lon_arr[lon_idx]:.2f}°E")
    
    # Değişkenleri oku (sadece seçilen grid için)
    print("\nDegiskenler okunuyor...")
    
    t2m = h5['t2m'][:, lat_idx, lon_idx]
    tp = h5['tp'][:, lat_idx, lon_idx]
    d2m = h5['d2m'][:, lat_idx, lon_idx]
    u10 = h5['u10'][:, lat_idx, lon_idx]
    v10 = h5['v10'][:, lat_idx, lon_idx]
    sp = h5['sp'][:, lat_idx, lon_idx]
    ssr = h5['ssr'][:, lat_idx, lon_idx]

print("\n" + "=" * 80)
print("VERİ İŞLEME VE PET HESAPLAMA")
print("=" * 80)

results = []

for t_idx, date in enumerate(dates):
    # 2004-2017 filtresi
    if date.year < 2004 or date.year > 2017:
        continue
    
    # Birim dönüşümleri
    temp_c = t2m[t_idx] - 273.15  # K -> °C
    dewpoint_c = d2m[t_idx] - 273.15  # K -> °C
    pressure_hpa = sp[t_idx] / 100  # Pa -> hPa
    radiation_mj = ssr[t_idx] / 1e6  # J/m² -> MJ/m²
    wind_speed = np.sqrt(u10[t_idx]**2 + v10[t_idx]**2)
    
    # Ay gün sayısı
    days_in_month = pd.Period(date, freq='M').days_in_month
    
    # Yağış: ERA5 monthly averaged'da tp günlük ortalama m olarak saklanıyor
    precip_mm = tp[t_idx] * 1000 * days_in_month  # m/gün -> mm/ay
    
    # Sıcaklık max/min tahmini (aylık veri için)
    temp_max = temp_c + 5
    temp_min = temp_c - 5
    
    # Yılın günü (ayın ortası için)
    doy = date.timetuple().tm_yday + 15
    
    # Hargreaves-Samani PET (günlük)
    pet_day = calculate_pet_hargreaves(
        temp_mean=temp_c,
        temp_max=temp_max,
        temp_min=temp_min,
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
        'Basinc_hPa': pressure_hpa,
        'Radyasyon_MJ_m2': radiation_mj,
        'PET_mm_gun': pet_day,
        'PET_mm': pet_monthly
    })

# DataFrame oluştur
havza_df = pd.DataFrame(results)

print(f"Toplam {len(havza_df)} aylik veri olusturuldu")
print(f"Tarih araligi: {havza_df['Tarih'].min().strftime('%Y-%m')} - {havza_df['Tarih'].max().strftime('%Y-%m')}")
print(f"Ortalama PET: {havza_df['PET_mm'].mean():.2f} mm/ay")
print(f"Toplam Yillik Ortalama PET: {havza_df.groupby('Yil')['PET_mm'].sum().mean():.2f} mm/yil")

# Çıktı DataFrame
output_df = havza_df[['Tarih', 'Yil', 'Ay', 'Yagis_mm', 'Sicaklik_C', 'PET_mm', 
                      'Cig_Noktasi_C', 'Ruzgar_m_s', 'Basinc_hPa', 'Radyasyon_MJ_m2']].copy()

output_df.columns = ['Tarih', 'Yıl', 'Ay', 'Yağış (mm/ay)', 'Sıcaklık (°C)', 'PET (mm/ay)',
                     'Çiğ Noktası (°C)', 'Rüzgar (m/s)', 'Basınç (hPa)', 'Radyasyon (MJ/m²)']

# Excel kaydet
output_file = script_dir / "Ihsaniye_MET_Hargreaves_Samani.xlsx"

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
                 'Hargreaves-Samani',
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
print("\nPET Hesaplama Yöntemi: Hargreaves-Samani")
print("Formül: PET = 0.0023 * Ra * (T + 17.8) * sqrt(Tmax - Tmin)")
print("=" * 80)
