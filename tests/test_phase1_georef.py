from road_extractor.georef import resolve_georeference


def test_bounds_pixel_to_geographic_coordinate():
    ref = resolve_georeference(
        "scene.jpg", 100, 50, bounds=(10.0, 20.0, 20.0, 30.0)
    )
    lon, lat = ref.pixel_to_coordinate(50, 25)
    assert ref.coordinate_space == "geographic"
    assert (lon, lat) == (15.0, 25.0)


def test_pixel_only_mode_does_not_invent_coordinates():
    ref = resolve_georeference("scene.jpg", 100, 50)
    assert ref.coordinate_space == "pixel"
    assert ref.pixel_to_coordinate(10, 20) is None
