import pytest
import numpy as np
import cv2
import json
import networkx as nx

from road_extractor.feasibility_routing import (
    compute_environmental_and_building_masks,
    build_traversability_cost_surface,
    find_grid_corridor_path,
    compute_route_metrics,
    find_existing_network_route,
    find_all_existing_network_routes,
    compute_all_feasibility_routes
)

def test_environmental_and_building_masks():
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    # Green vegetation block
    rgb[20:40, 20:40] = [30, 200, 40]
    # Building block (high contrast/edges)
    rgb[60:80, 60:80] = [220, 220, 220]
    
    road_mask = np.zeros((100, 100), dtype=np.uint8)
    veg_mask, bld_mask, water_mask = compute_environmental_and_building_masks(rgb, road_mask)
    
    assert veg_mask[30, 30] == True
    assert veg_mask[70, 70] == False
    assert bld_mask[70, 70] == True

def test_cost_surface_and_corridor_path():
    rgb = np.full((100, 100, 3), 128, dtype=np.uint8)
    road_mask = np.zeros((100, 100), dtype=np.uint8)
    cost, veg, bld = build_traversability_cost_surface(rgb, road_mask)
    
    # Place a large building obstacle in the middle
    cost[40:60, 20:80] = 2000.0
    
    start_pt = (50.0, 10.0)
    end_pt = (50.0, 90.0)
    
    path = find_grid_corridor_path(cost, start_pt, end_pt, scale=2)
    assert len(path) >= 2
    assert path[0] == [50.0, 10.0]
    assert path[-1] == [50.0, 90.0]

def test_route_metrics_calculation():
    veg_mask = np.zeros((100, 100), dtype=bool)
    building_mask = np.zeros((100, 100), dtype=bool)
    road_mask = np.zeros((100, 100), dtype=np.uint8)
    
    # Add a tree patch
    veg_mask[40:60, 40:60] = True
    
    # Path that bypasses the tree patch
    path = [[10.0, 10.0], [90.0, 10.0]]
    metrics = compute_route_metrics(path, veg_mask, building_mask, road_mask)
    
    assert metrics["tree_preservation_pct"] == 100.0
    assert metrics["buildings_affected"] == 0
    assert "Optimal" in metrics["environmental_rating"] or "Feasible" in metrics["feasibility_status"]

def test_find_all_existing_network_routes_with_gaps():
    G = nx.Graph()
    # Component 1 (near start)
    G.add_node("1", x=10.0, y=10.0)
    G.add_node("2", x=50.0, y=10.0)
    G.add_edge("1", "2", length=40.0, pixels=json.dumps([[10.0, 10.0], [50.0, 10.0]]))
    
    # Component 2 (gap of 20px from (50,10) to (70,10))
    G.add_node("3", x=70.0, y=10.0)
    G.add_node("4", x=100.0, y=10.0)
    G.add_edge("3", "4", length=30.0, pixels=json.dumps([[70.0, 10.0], [100.0, 10.0]]))
    
    routes = find_all_existing_network_routes(
        graph=G,
        start_pt=(10.0, 10.0),
        end_pt=(100.0, 10.0),
        max_routes=2,
        bridge_threshold=30.0
    )
    
    assert len(routes) >= 1
    assert routes[0]["route_type"] == "existing"
    assert routes[0]["badge"] == "EXISTING NETWORK"
    assert routes[0]["buildings_affected"] == 0
    assert routes[0]["tree_preservation_pct"] == 100.0

def test_compute_all_feasibility_routes():
    rgb = np.full((200, 200, 3), 128, dtype=np.uint8)
    road_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.line(road_mask, (20, 20), (180, 20), 255, 4)
    cv2.line(road_mask, (180, 20), (180, 180), 255, 4)
    
    G = nx.Graph()
    G.add_node("1", x=20.0, y=20.0)
    G.add_node("2", x=180.0, y=20.0)
    G.add_node("3", x=180.0, y=180.0)
    G.add_edge("1", "2", length=160.0, pixels=json.dumps([[20.0, 20.0], [180.0, 20.0]]))
    G.add_edge("2", "3", length=160.0, pixels=json.dumps([[180.0, 20.0], [180.0, 180.0]]))
    
    routes = compute_all_feasibility_routes(
        rgb=rgb,
        road_mask=road_mask,
        graph=G,
        start_pt=(20.0, 20.0),
        end_pt=(180.0, 180.0),
        max_routes=3
    )
    
    assert len(routes) >= 2
    # Option 1 is existing road route
    assert routes[0]["route_type"] == "existing"
    assert routes[0]["badge"] == "EXISTING NETWORK"
    # Option 2 is eco new route
    assert routes[1]["route_type"] == "eco_new"
    assert routes[1]["badge"] == "FEASIBLE NEW CORRIDOR"
    assert routes[1]["buildings_affected"] == 0
