import xarray as xr
import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point
import os

# Dosya yolları
nc_path = r'c:\Users\user\Desktop\mounthly_modeling_ihsaniye\temp_data.nc'
shp_path = r'c:\Users\user\Desktop\mounthly_modeling_ihsaniye\02- İhasniye Havzası Sınırlar\İhsaniye_Barajı_Sınır.shp'
output_folder = r'c:\Users\user\Desktop\mounthly_modeling_ihsaniye\03- İhsaniye MET'

# Havza sınırını oku
print("="*70)
print("İHSANİYE HAVZASI METEOROLOJİK VERİ ÇIKARTMA")
print("="*70)

gdf = gpd.read_file(shp_path)
havza_polygon = gdf.geometry.values[0]
havza_bounds = gdf.total_bounds  # [minx, miny, maxx, maxy]

print(f"\nHavza Sınırları:")
print(f"  Min Lon: {havza_bounds[0]:.4f}, Max Lon: {havza_bounds[2]:.4f}")
print(f"  Min Lat: {havza_bounds[1]:.4f}, Max Lat: {havza_bounds[3]:.4f}")

# NetCDF dosyasını oku
ds = xr.open_dataset(nc_path)

# Grid noktalarını al
lats = ds.latitude.values
lons = ds.longitude.values

print(f"\nGrid Çözünürlüğü: 0.1° x 0.1°")
print(f"Toplam Grid Noktası: {len(lats)} x {len(lons)} = {len(lats)*len(lons)}")

# Havza içindeki veya yakınındaki grid noktalarını bul
grid_points = []
for lat in lats:
    for lon in lons:
        point = Point(lon, lat)
        distance = havza_polygon.distance(point)
        is_inside = havza_polygon.contains(point)
        grid_points.append({
            'lat': lat,
            'lon': lon,
            'distance': distance,
            'inside': is_inside
        })

grid_df = pd.DataFrame(grid_points)

# Havza içindeki noktaları bul
inside_points = grid_df[grid_df['inside'] == True]

print(f"\n" + "-"*70)
print("GRID NOKTASI ANALİZİ")
print("-"*70)

if len(inside_points) > 0:
    print(f"\nHavza içinde {len(inside_points)} grid noktası bulundu:")
    for _, row in inside_points.iterrows():
        print(f"  Lat: {row['lat']:.2f}, Lon: {row['lon']:.2f}")
    
    # Havza merkezine en yakın iç noktayı seç
    havza_centroid = havza_polygon.centroid
    inside_points = inside_points.copy()
    inside_points['dist_to_center'] = inside_points.apply(
        lambda r: Point(r['lon'], r['lat']).distance(havza_centroid), axis=1)
    selected_point = inside_points.loc[inside_points['dist_to_center'].idxmin()]
    selection_method = "Havza İçi"
else:
    print("\nHavza içinde grid noktası bulunamadı!")
    print("En yakın grid noktası seçiliyor...")
    
    # En yakın noktayı bul
    selected_point = grid_df.loc[grid_df['distance'].idxmin()]
    selection_method = "En Yakın"

selected_lat = selected_point['lat']
selected_lon = selected_point['lon']

print(f"\n*** SEÇİLEN GRİD NOKTASI ***")
print(f"  Enlem (Lat): {selected_lat:.2f}°")
print(f"  Boylam (Lon): {selected_lon:.2f}°")
print(f"  Seçim Yöntemi: {selection_method}")
if selection_method == "En Yakın":
    print(f"  Havzaya Uzaklık: {selected_point['distance']*111:.2f} km (yaklaşık)")

# 2004-2017 verilerini çek
print(f"\n" + "-"*70)
print("VERİ ÇIKARTMA (2004-2017)")
print("-"*70)

# Zaman filtreleme
ds_filtered = ds.sel(valid_time=slice('2004-01-01', '2017-12-31'))
ds_point = ds_filtered.sel(latitude=selected_lat, longitude=selected_lon, method='nearest')

# Değişkenleri çıkart
variables = {
    't2m': '2m Sıcaklık (K)',
    'd2m': '2m Çiğ Noktası (K)',
    'tp': 'Toplam Yağış (m)',
    'ssr': 'Yüzey Net Kısa Dalga Radyasyonu (J/m²)',
    'str': 'Yüzey Net Uzun Dalga Radyasyonu (J/m²)',
    'strd': 'Yüzey Aşağı Uzun Dalga Radyasyonu (J/m²)',
    'u10': '10m U Rüzgar (m/s)',
    'v10': '10m V Rüzgar (m/s)',
    'sp': 'Yüzey Basıncı (Pa)'
}

# DataFrame oluştur
data_dict = {'Tarih': pd.to_datetime(ds_point.valid_time.values)}

for var in ds_point.data_vars:
    data_dict[var] = ds_point[var].values

met_df = pd.DataFrame(data_dict)
met_df['Yil'] = met_df['Tarih'].dt.year
met_df['Ay'] = met_df['Tarih'].dt.month

# Birim dönüşümleri
met_df['t2m_C'] = met_df['t2m'] - 273.15  # Kelvin -> Celsius
met_df['d2m_C'] = met_df['d2m'] - 273.15  # Kelvin -> Celsius

# Yağış: ERA5 monthly averaged'da tp günlük ortalama m olarak saklanıyor
# Aylık toplam için: günlük ortalama (m) * 1000 (mm) * ay gün sayısı
met_df['days_in_month'] = met_df['Tarih'].apply(lambda x: pd.Period(x, freq='M').days_in_month)
met_df['tp_mm'] = met_df['tp'] * 1000 * met_df['days_in_month']  # m/gün -> mm/ay

met_df['sp_hPa'] = met_df['sp'] / 100  # Pa -> hPa

# Rüzgar hızı hesapla
met_df['wind_speed'] = np.sqrt(met_df['u10']**2 + met_df['v10']**2)

print(f"Toplam {len(met_df)} aylık veri çıkartıldı.")
print(f"Tarih aralığı: {met_df['Tarih'].min().strftime('%Y-%m')} - {met_df['Tarih'].max().strftime('%Y-%m')}")

# Excel'e kaydet
output_excel = os.path.join(output_folder, 'Ihsaniye_MET_2004_2017.xlsx')

with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
    # Ana veri
    export_df = met_df[['Tarih', 'Yil', 'Ay', 't2m_C', 'd2m_C', 'tp_mm', 
                        'wind_speed', 'sp_hPa', 'ssr', 'str', 'strd']].copy()
    export_df.columns = ['Tarih', 'Yıl', 'Ay', 'Sıcaklık (°C)', 'Çiğ Noktası (°C)', 
                         'Yağış (mm/ay)', 'Rüzgar Hızı (m/s)', 'Basınç (hPa)',
                         'Net Kısa Dalga (J/m²)', 'Net Uzun Dalga (J/m²)', 
                         'Aşağı Uzun Dalga (J/m²)']
    export_df.to_excel(writer, sheet_name='Aylik_Veri', index=False)
    
    # Yıllık pivot - Yağış
    pivot_precip = met_df.pivot_table(index='Yil', columns='Ay', values='tp_mm', aggfunc='first')
    ay_isimleri = {1: 'Ocak', 2: 'Şubat', 3: 'Mart', 4: 'Nisan', 5: 'Mayıs', 6: 'Haziran',
                   7: 'Temmuz', 8: 'Ağustos', 9: 'Eylül', 10: 'Ekim', 11: 'Kasım', 12: 'Aralık'}
    pivot_precip.columns = [ay_isimleri[c] for c in pivot_precip.columns]
    pivot_precip = pivot_precip.reset_index().rename(columns={'Yil': 'Yıl'})
    pivot_precip.to_excel(writer, sheet_name='Yagis_mm_ay', index=False)
    
    # Yıllık pivot - Sıcaklık
    pivot_temp = met_df.pivot_table(index='Yil', columns='Ay', values='t2m_C', aggfunc='first')
    pivot_temp.columns = [ay_isimleri[c] for c in pivot_temp.columns]
    pivot_temp = pivot_temp.reset_index().rename(columns={'Yil': 'Yıl'})
    pivot_temp.to_excel(writer, sheet_name='Sicaklik_C', index=False)
    
    # Grid bilgisi
    info_df = pd.DataFrame({
        'Bilgi': ['Seçilen Grid Noktası Enlemi', 'Seçilen Grid Noktası Boylamı', 
                  'Seçim Yöntemi', 'Veri Kaynağı', 'Çözünürlük'],
        'Değer': [f'{selected_lat:.2f}°', f'{selected_lon:.2f}°', 
                  selection_method, 'ERA5 (data_stream-moda.nc)', '0.1° x 0.1°']
    })
    info_df.to_excel(writer, sheet_name='Grid_Bilgisi', index=False)

print(f"\nExcel dosyası kaydedildi: {output_excel}")

# HARİTA OLUŞTUR
print(f"\n" + "-"*70)
print("HARİTA OLUŞTURULUYOR")
print("-"*70)

fig, ax = plt.subplots(1, 1, figsize=(12, 10))

# Havza sınırını çiz
gdf.plot(ax=ax, facecolor='lightblue', edgecolor='darkblue', linewidth=2, alpha=0.5, label='Havza Sınırı')

# Yakın grid noktalarını göster
nearby_points = grid_df[(grid_df['lat'] >= havza_bounds[1] - 0.2) & 
                         (grid_df['lat'] <= havza_bounds[3] + 0.2) &
                         (grid_df['lon'] >= havza_bounds[0] - 0.2) & 
                         (grid_df['lon'] <= havza_bounds[2] + 0.2)]

# Tüm yakın grid noktaları (gri)
ax.scatter(nearby_points['lon'], nearby_points['lat'], 
           c='gray', s=50, marker='s', alpha=0.5, label='Grid Noktaları (0.1°)', zorder=2)

# Havza içindeki noktalar (yeşil)
if len(inside_points) > 0:
    ax.scatter(inside_points['lon'], inside_points['lat'], 
               c='green', s=100, marker='s', alpha=0.8, label='Havza İçi Grid', zorder=3)

# Seçilen nokta (kırmızı yıldız)
ax.scatter(selected_lon, selected_lat, 
           c='red', s=300, marker='*', edgecolor='black', linewidth=1.5,
           label=f'Seçilen Grid ({selected_lat:.2f}°, {selected_lon:.2f}°)', zorder=5)

# Havza merkezi
centroid = havza_polygon.centroid
ax.scatter(centroid.x, centroid.y, 
           c='blue', s=100, marker='+', linewidth=3, label='Havza Merkezi', zorder=4)

# Grid çizgileri
for lat in nearby_points['lat'].unique():
    ax.axhline(y=lat, color='gray', linestyle='--', linewidth=0.5, alpha=0.3)
for lon in nearby_points['lon'].unique():
    ax.axvline(x=lon, color='gray', linestyle='--', linewidth=0.5, alpha=0.3)

# Başlık ve etiketler
ax.set_xlabel('Boylam (°E)', fontsize=12)
ax.set_ylabel('Enlem (°N)', fontsize=12)
ax.set_title('İhsaniye Havzası - Grid Noktası Seçimi\n(ERA5 0.1° x 0.1° Çözünürlük)', fontsize=14, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)

# Sınırları ayarla
ax.set_xlim(havza_bounds[0] - 0.15, havza_bounds[2] + 0.15)
ax.set_ylim(havza_bounds[1] - 0.15, havza_bounds[3] + 0.15)

# Grid
ax.grid(True, linestyle=':', alpha=0.5)

# Kaydet
map_path = os.path.join(output_folder, 'Ihsaniye_Grid_Haritasi.png')
plt.tight_layout()
plt.savefig(map_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"Harita kaydedildi: {map_path}")

print(f"\n" + "="*70)
print("İŞLEM TAMAMLANDI")
print("="*70)
print(f"\nÇıktı Dosyaları:")
print(f"  1. {output_excel}")
print(f"  2. {map_path}")

# Temizlik
ds.close()
