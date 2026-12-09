import requests
import polyline
import math
import time
import geopandas as gpd
from concurrent.futures import ThreadPoolExecutor, as_completed
from shapely import Point, LineString, MultiLineString, coords
from shapely.ops import transform
from pyproj import Transformer
from eathlete.preprocessing.config import CONNECTION_RETRY_ATTEMPTS, CONNECTION_RETRY_DELAY_S



class GraphHopperRouter:
    """Request truck routing data from GraphHopper."""
    def __init__(self, base_url: str, profile: str, timeout: int = 30, max_workers: int = 4):
            self.base_url = base_url
            self.profile = profile
            self.timeout = timeout
            self.max_workers = max_workers
            # Use session for connection pooling
            self.session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(
                pool_connections=max_workers,
                pool_maxsize=max_workers * 2,
                max_retries=3
            )
            self.session.mount('http://', adapter)
            self.session.mount('https://', adapter)
            # geodata transformer
            self.transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
            self.inv_transformer = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)

    def route_od(self, origin: Point, destination: Point, truncation_geometry=None,
                 location_subregions=None):
        """
        Request a truck route or its crossing of the simulation boundary.

        :param origin: Shapely point in WGS 84 with longitude as x.
        :param destination: Shapely point in WGS 84 with longitude as x.
        :param truncation_geometry: Optional WGS 84 boundary polygon or multipolygon.
        :param location_subregions: WGS 84 GeoDataFrame with geometries and NUTS codes for truncation.
        :return: Route coordinates and segment details with distances in metres and times in seconds, or boundary-crossing data when truncating.
        """
        params = {
            "point": [f"{origin.y},{origin.x}", f"{destination.y},{destination.x}"],
            "profile": self.profile,
            "instructions": "false",  # do not include turn-by-turn instructions
            "calc_points": "true",  # include route geometry
            "points_encoded": "true",  # return route in compressed format
            "details": ["distance", "time", "edge_id", "road_environment"],
        }

        response = None
        connection_error = None
        for connection_attempt in range(CONNECTION_RETRY_ATTEMPTS):
            try:
                response = self.session.get(f"{self.base_url}/route", params=params, timeout=self.timeout)
                break
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as error:
                connection_error = error
                if connection_attempt < CONNECTION_RETRY_ATTEMPTS - 1:
                    time.sleep(CONNECTION_RETRY_DELAY_S)
        if response is None:
            raise connection_error or RuntimeError("GraphHopper routing request failed without a response.")

        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as http_error:
            try:
                detail = response.json().get("message", response.text)
            except requests.exceptions.JSONDecodeError:
                detail = response.text
            raise RuntimeError(f"Routing request failed ({response.status_code}): {detail}") from http_error

        route_data = response.json()["paths"][0]

        if truncation_geometry is not None:
            return self._get_truncation_data(route_data, truncation_geometry, location_subregions)

        total_distance_m = route_data["distance"]
        total_time_s = route_data["time"] / 1000  # is returned in ms
        route_coordinates = polyline.decode(route_data["points"], precision=5)
        details = route_data.get("details", {})

        time_by_interval = {(start, end): time_ms / 1000 for start, end, time_ms in details.get("time", [])}
        segments = [{
            "start_index": start,
            "end_index": end,
            "distance_m": distance_m,
            "time_s": time_by_interval.get((start, end)),
        } for start, end, distance_m in details.get("distance", [])]
        edge_id_details = [
            {"start_index": start, "end_index": end, "edge_id": edge_id}
            for start, end, edge_id in details.get("edge_id", [])
        ]
        road_environment_details = [
            {"start_index": start, "end_index": end, "environment": environment}
            for start, end, environment in details.get("road_environment", [])
        ]

        return {
            "total_distance_m": total_distance_m,
            "total_time_s": total_time_s,
            "route_coordinates": route_coordinates,
            "segments": segments,
            "edge_ids": edge_id_details,
            "road_environment": road_environment_details,
        }


    def route_batch(self, origins, destinations, truncation_geometry=None,
                    location_subregions=None):
        """
        Route origin?destination pairs concurrently and preserve input order.

        :param origins: Sequence of WGS 84 Shapely points in (longitude, latitude) order.
        :param destinations: Matching sequence of destination points, one per origin.
        :param truncation_geometry: Optional WGS 84 boundary polygon or multipolygon shared by all pairs.
        :param location_subregions: WGS 84 GeoDataFrame with geometries and NUTS codes for truncation.
        :return: List of route or boundary-crossing dictionaries in input order. Failed requests produce an error dictionary.
        """
        results = [None] * len(origins)  # Pre-allocate to preserve order

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {
                executor.submit(
                    self.route_od,
                    origins[i],
                    destinations[i],
                    truncation_geometry=truncation_geometry,
                    location_subregions=location_subregions,
                ): i
                for i in range(len(results))
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    results[idx] = {"error": str(e)}

        return results

    def find_point_connected_to_reference(self, point, polygon, nuts_code: str, reference_point: Point):
        """Find the closest point inside ``polygon`` that can route to ``reference_point``."""
        point_projected = transform(self.transformer.transform, point)
        polygon_projected = transform(self.transformer.transform, polygon)

        search_radii_m = (1_000, 2_500, 5_000, 10_000, 20_000, 40_000)
        candidates_per_ring = 16

        for radius_m in search_radii_m:
            projected_candidates = [
                Point(
                    point_projected.x + radius_m * math.cos(2 * math.pi * idx / candidates_per_ring),
                    point_projected.y + radius_m * math.sin(2 * math.pi * idx / candidates_per_ring),
                )
                for idx in range(candidates_per_ring)
            ]
            projected_candidates = [
                candidate
                for candidate in projected_candidates
                if polygon_projected.covers(candidate)
            ]

            if not projected_candidates:
                continue

            candidates = [
                transform(self.inv_transformer.transform, candidate)
                for candidate in projected_candidates
            ]
            route_results = self.route_batch(candidates, [reference_point] * len(candidates))

            accessible_points = []
            for route_result in route_results:
                if not route_result or "error" in route_result:
                    continue

                route_coordinates = route_result.get("route_coordinates")
                if not route_coordinates:
                    continue

                snapped_lat, snapped_lon = route_coordinates[0]
                snapped_point = Point(snapped_lon, snapped_lat)
                if not polygon.covers(snapped_point):
                    continue

                snapped_point_projected = transform(self.transformer.transform, snapped_point)
                distance_m = point_projected.distance(snapped_point_projected)
                accessible_points.append((distance_m, snapped_point))

            if accessible_points:
                return min(accessible_points, key=lambda item: item[0])[1]

        raise RuntimeError(
            f"No point connected to the routing reference with profile '{self.profile}' found within "
            f"{search_radii_m[-1]} m of ({point.x}, {point.y}) (NUTS region: {nuts_code})."
        )


    def _get_truncation_data(self, route_data, truncation_geometry, location_subregions):
        """Process a single route geometry. Helper function for parallel processing."""
        no_pass_dict = {
                    "passes_region": False,
                    "trunc_loading_region": None,
                    "entry_point": None,
                    "dist_before_entry": None,
                    "trunc_unloading_region": None,
                    "exit_point": None,
                    "dist_after_exit": None,
                }

        # get route coords
        route_coordinates = polyline.decode(route_data["points"], precision=5)
        # transform to EPSG 3035 for more precise distances
        route_coordinates = [self.transformer.transform(lon, lat) for lat, lon in route_coordinates]

        # get the intersection of the route and the polygon
        truncation_geometry = transform(self.transformer.transform, truncation_geometry)

        # GraphHopper represents a valid zero-distance route with one coordinate.
        # Shapely cannot construct a LineString from exactly one point, so handle
        # this result directly before processing normal route geometries.
        if len(route_coordinates) == 1:
            route_point = Point(route_coordinates[0])
            if not truncation_geometry.covers(route_point):
                return no_pass_dict

            route_point_coords = Point(self.inv_transformer.transform(route_point.x, route_point.y))
            matching_regions = location_subregions.loc[
                location_subregions.geometry.covers(route_point_coords), "nuts_code"
            ]

            containing_region = matching_regions.iloc[0]
            return {
                "passes_region": True,
                "trunc_loading_region": containing_region,
                "entry_point": route_point_coords,
                "dist_before_entry": 0.0,
                "trunc_unloading_region": containing_region,
                "exit_point": route_point_coords,
                "dist_after_exit": 0.0,
            }

        route_geom = LineString(route_coordinates)  # Now in EPSG:3035
        intersection = route_geom.intersection(truncation_geometry)

        if not route_geom.intersection(truncation_geometry).is_empty:
            # handle MultiLineStrings
            if isinstance(intersection, LineString):
                intersection_parts = [intersection]
            elif isinstance(intersection, MultiLineString):
                intersection_parts = list(intersection.geoms)
            else:
                raise NotImplementedError
            # endpoints refers to all start and end points of contained LineStrings
            endpoints = [Point(coords) for part in intersection_parts for coords in (part.coords[0], part.coords[-1])]
            epsilon = 5000  # one kilometre

            entry_point = min(endpoints, key=route_geom.project)
            entry_point_coords = Point(self.inv_transformer.transform(entry_point.x, entry_point.y))
            dist_before_entry = route_geom.project(entry_point)
            entry_region_calc_point = route_geom.interpolate(dist_before_entry + epsilon)

            exit_point = max(endpoints, key=route_geom.project)
            exit_point_coords = Point(self.inv_transformer.transform(exit_point.x, exit_point.y))
            dist_until_exit = route_geom.project(exit_point)
            dist_after_exit = route_geom.length - dist_until_exit
            exit_region_calc_point = route_geom.interpolate(dist_until_exit - epsilon)

            # determine entry and exit NUTS region
            points_gdf = gpd.GeoDataFrame(
                {"point_type": ["entry", "exit"]},
                geometry=[entry_region_calc_point, exit_region_calc_point],
                crs="EPSG:3035",
            ).to_crs(location_subregions.crs)

            matches = gpd.sjoin(
                points_gdf,
                location_subregions[["nuts_code", "geometry"]],
                how="left",
                predicate="within",
            )
            codes = matches.set_index("point_type")["nuts_code"]

            trunc_loading_region = codes.get("entry")
            trunc_unloading_region = codes.get("exit")
            passes_region = True

        else:
            return no_pass_dict

        return {
            "passes_region": passes_region,
            "trunc_loading_region": trunc_loading_region,
            "entry_point": entry_point_coords,
            "dist_before_entry": dist_before_entry,
            "trunc_unloading_region": trunc_unloading_region,
            "exit_point": exit_point_coords,
            "dist_after_exit": dist_after_exit,
        }
