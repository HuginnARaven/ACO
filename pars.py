import requests

def fetch_data_from_url(url):
    try:
        print(f"Завантаження даних з: {url} ...")
        response = requests.get(url)
        response.raise_for_status()
        return response.text
    except Exception as e:
        print(f"Помилка при завантаженні: {e}")
        return None

def parse_vrp_data(raw_data):
    if raw_data is None:
        return [], {}, 0

    lines = raw_data.strip().split('\n')
    lines = [line.strip() for line in lines if line.strip()]
    
    meta = lines[0].split()
    capacity = int(meta[1])
    

    depot_line = lines[1].split()
    depot_x, depot_y = float(depot_line[0]), float(depot_line[1])
    
    coords = [[depot_x, depot_y]]
    demand = {0: 0} 
    
    customer_lines = lines[2:]

    for i, line in enumerate(customer_lines):
        parts = line.split()
        if len(parts) >= 3:
            x, y = float(parts[0]), float(parts[1])
            q = int(parts[2])
            
            coords.append([x, y])
            demand[i + 1] = q
            
    return coords, demand, capacity
