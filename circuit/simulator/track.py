
import pygame
import math
import numpy as np

from config import (
    WORLD_WIDTH, 
    WORLD_HEIGHT,
    SCREEN_WIDTH,
    SCREEN_HEIGHT
)


class Track:

    def __init__(
        self,
        waypoints,
        road_width,
        point_spacing=5,
        samples_per_segment=30
    ):

        self.waypoints = waypoints
        self.road_width = road_width
        self.half_width = road_width / 2

        self.point_spacing = point_spacing
        self.samples_per_segment = samples_per_segment

        self.centerline = []
        self.left_boundary = []
        self.right_boundary = []

        # Progress tracking data
        self.segment_vectors = []
        self.segment_lengths = []
        self.cumulative_distances = []

        self.road_polygon = []
        self.collision_mask = None

        self.generate_track()

    # ---------------------------------
    # CATMULL-ROM SPLINE
    # ---------------------------------

    @staticmethod
    def catmull_rom(p0, p1, p2, p3, t):

        t2 = t * t
        t3 = t2 * t

        x = 0.5 * (
            2 * p1[0]
            + (-p0[0] + p2[0]) * t
            + (2*p0[0] - 5*p1[0] + 4*p2[0] - p3[0]) * t2
            + (-p0[0] + 3*p1[0] - 3*p2[0] + p3[0]) * t3
        )

        y = 0.5 * (
            2 * p1[1]
            + (-p0[1] + p2[1]) * t
            + (2*p0[1] - 5*p1[1] + 4*p2[1] - p3[1]) * t2
            + (-p0[1] + 3*p1[1] - 3*p2[1] + p3[1]) * t3
        )

        return (x, y)

    # ---------------------------------
    # GENERATE OPEN SPLINE
    # ---------------------------------

    def generate_spline(self):

        points = self.waypoints
        n = len(points)

        dense_points = []

        for i in range(n - 1):

            # Extrapolate endpoints instead of wrapping around
            p0 = points[i - 1] if i > 0 else (
                2 * points[0][0] - points[1][0],
                2 * points[0][1] - points[1][1]
            )

            p1 = points[i]
            p2 = points[i + 1]

            p3 = points[i + 2] if i + 2 < n else (
                2 * points[-1][0] - points[-2][0],
                2 * points[-1][1] - points[-2][1]
            )

            for j in range(self.samples_per_segment):

                t = j / self.samples_per_segment

                point = self.catmull_rom(
                    p0, p1, p2, p3, t
                )

                dense_points.append(point)

        # Include the final endpoint
        dense_points.append(points[-1])

        return dense_points

    # ---------------------------------
    # ARC LENGTH RESAMPLING (OPEN)
    # ---------------------------------

    def resample_points(self, points):

        cumulative = [0.0]

        for i in range(1, len(points)):

            p1 = points[i - 1]
            p2 = points[i]

            distance = math.hypot(
                p2[0] - p1[0],
                p2[1] - p1[1]
            )

            cumulative.append(
                cumulative[-1] + distance
            )

        total_length = cumulative[-1]

        result = []

        segment = 0
        target_distance = 0.0

        while target_distance < total_length:

            while (
                segment < len(cumulative) - 2
                and cumulative[segment + 1] < target_distance
            ):
                segment += 1

            p1 = points[segment]
            p2 = points[segment + 1]

            segment_length = (
                cumulative[segment + 1]
                - cumulative[segment]
            )

            if segment_length <= 1e-9:
                segment += 1
                continue

            t = (
                target_distance - cumulative[segment]
            ) / segment_length

            x = p1[0] + (p2[0] - p1[0]) * t
            y = p1[1] + (p2[1] - p1[1]) * t

            result.append((x, y))

            target_distance += self.point_spacing

        # Always preserve the final endpoint
        result.append(points[-1])

        return result

    # ---------------------------------
    # GENERATE ROAD BOUNDARIES (OPEN)
    # ---------------------------------

    def generate_boundaries(self):

        self.left_boundary = []
        self.right_boundary = []

        n = len(self.centerline)

        for i in range(n):

            current = self.centerline[i]

            # Handle first point
            if i == 0:

                next_point = self.centerline[i + 1]

                dx = next_point[0] - current[0]
                dy = next_point[1] - current[1]

                length = math.hypot(dx, dy)

                dx /= length
                dy /= length

                nx, ny = -dy, dx

            # Handle last point
            elif i == n - 1:

                previous = self.centerline[i - 1]

                dx = current[0] - previous[0]
                dy = current[1] - previous[1]

                length = math.hypot(dx, dy)

                dx /= length
                dy /= length

                nx, ny = -dy, dx

            # Handle intermediate points
            else:

                previous = self.centerline[i - 1]
                next_point = self.centerline[i + 1]

                d1x = current[0] - previous[0]
                d1y = current[1] - previous[1]

                d2x = next_point[0] - current[0]
                d2y = next_point[1] - current[1]

                l1 = math.hypot(d1x, d1y)
                l2 = math.hypot(d2x, d2y)

                d1x /= l1
                d1y /= l1

                d2x /= l2
                d2y /= l2

                n1x, n1y = -d1y, d1x
                n2x, n2y = -d2y, d2x

                # Average normal
                mx = n1x + n2x
                my = n1y + n2y

                mlen = math.hypot(mx, my)

                if mlen < 1e-9:
                    mx, my = n1x, n1y
                    mlen = 1.0

                mx /= mlen
                my /= mlen

                denominator = mx * n1x + my * n1y

                if abs(denominator) < 0.5:
                    offset = self.half_width
                else:
                    offset = min(
                        self.half_width / abs(denominator),
                        self.half_width * 1.5
                    )

                left = (
                    current[0] + mx * offset,
                    current[1] + my * offset
                )

                right = (
                    current[0] - mx * offset,
                    current[1] - my * offset
                )

                self.left_boundary.append(left)
                self.right_boundary.append(right)

                continue

            # Endpoint boundaries
            left = (
                current[0] + nx * self.half_width,
                current[1] + ny * self.half_width
            )

            right = (
                current[0] - nx * self.half_width,
                current[1] - ny * self.half_width
            )

            self.left_boundary.append(left)
            self.right_boundary.append(right)

    # ---------------------------------
    # GENERATE COMPLETE TRACK
    # ---------------------------------

    def generate_track(self):

        if len(self.waypoints) < 4:
            raise ValueError(
                "At least 4 waypoints are required"
            )

        dense_points = self.generate_spline()

        self.centerline = self.resample_points(
            dense_points
        )

        self.generate_boundaries()

        # Open road surface polygon:
        # left boundary forward + right boundary backward
        self.road_polygon = (
            self.left_boundary +
            self.right_boundary[::-1]
        )
        
        self.prepare_progress_data()
        self.generate_collision_mask()

    # ---------------------------------
    # COLLISION MASK
    # ---------------------------------

    def generate_collision_mask(self):

        mask_surface = pygame.Surface(
            (WORLD_WIDTH, WORLD_HEIGHT),
            pygame.SRCALPHA
        )

        mask_surface.fill((0, 0, 0, 0))

        pygame.draw.polygon(
            mask_surface,
            (255, 255, 255, 255),
            self.road_polygon
        )

        self.collision_mask = pygame.mask.from_surface(
            mask_surface
        )

    def is_on_track(self, car_position):

        x = int(car_position[0])
        y = int(car_position[1])

        if not (
            0 <= x < SCREEN_WIDTH
            and 0 <= y < SCREEN_HEIGHT
        ):
            return False

        return self.collision_mask.get_at((x, y)) == 1

    # ---------------------------------
    # TRACK HEADING
    # ---------------------------------

    def get_heading_at(self, index):

        n = len(self.centerline)

        index = max(0, min(index, n - 1))

        if index == 0:
            p1 = self.centerline[0]
            p2 = self.centerline[1]

        elif index == n - 1:
            p1 = self.centerline[-2]
            p2 = self.centerline[-1]

        else:
            p1 = self.centerline[index - 1]
            p2 = self.centerline[index + 1]

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        return math.atan2(dy, dx)

    # ---------------------------------
    # DRAW TRACK
    # ---------------------------------

    def draw(self, screen):

        screen.fill((40, 120, 40))

        # Road surface
        pygame.draw.polygon(
            screen,
            (80, 80, 80),
            self.road_polygon
        )

        # Road boundaries - OPEN
        pygame.draw.lines(
            screen,
            (255, 255, 255),
            False,
            self.left_boundary,
            2
        )

        pygame.draw.lines(
            screen,
            (255, 255, 255),
            False,
            self.right_boundary,
            2
        )

        # Centerline - OPEN
        pygame.draw.lines(
            screen,
            (220, 220, 0),
            False,
            self.centerline,
            1
        )

        # Original control waypoints
        for point in self.waypoints:

            pygame.draw.circle(
                screen,
                (0, 150, 255),
                (int(point[0]), int(point[1])),
                5
            )

        # Start and finish markers
        pygame.draw.circle(
            screen, (0, 255, 0),
            tuple(map(int, self.centerline[0])), 8
        )

        pygame.draw.circle(
            screen, (255, 0, 0),
            tuple(map(int, self.centerline[-1])), 8
        )

    def prepare_progress_data(self):

        centerline = np.asarray(
            self.centerline,
            dtype=np.float32
        )

        # Segment vectors
        self.segment_vectors = (
            centerline[1:] - centerline[:-1]
        )

        # Segment lengths
        self.segment_lengths = np.linalg.norm(
            self.segment_vectors,
            axis=1
        )

        # Avoid zero-length segments
        self.segment_lengths = np.maximum(
            self.segment_lengths,
            1e-8
        )

        # Cumulative distance
        self.cumulative_distances = np.concatenate([
            [0.0],
            np.cumsum(self.segment_lengths)
        ])

        # Actual track length
        self.track_length = float(
            self.cumulative_distances[-1]
        )

    def project_position(self, position, previous_segment=None, search_window=15):

        position = np.asarray(
            position,
            dtype=np.float32
        )

        n = len(self.segment_vectors)

        # Select candidate segments
        if previous_segment is None:

            candidate_indices = np.arange(n)

        else:

            start = max(
                0,
                previous_segment - search_window
            )

            end = min(
                n,
                previous_segment + search_window + 1
            )

            candidate_indices = np.arange(
                start,
                end
            )

        # Segment start points
        starts = np.asarray(
            self.centerline[:-1],
            dtype=np.float32
        )

        candidate_starts = starts[candidate_indices]

        candidate_vectors = self.segment_vectors[
            candidate_indices
        ]

        # Vector from segment start to car
        relative = (
            position - candidate_starts
        )

        # Projection parameter
        t = np.sum(
            relative * candidate_vectors,
            axis=1
        ) / (
            self.segment_lengths[candidate_indices] ** 2
        )

        t = np.clip(t, 0.0, 1.0)

        # Project onto segments
        projected = (
            candidate_starts
            + t[:, None] * candidate_vectors
        )

        # Distance to projections
        distances = np.linalg.norm(
            projected - position,
            axis=1
        )

        best_local_index = int(
            np.argmin(distances)
        )

        segment_index = int(
            candidate_indices[best_local_index]
        )

        projection_t = float(
            t[best_local_index]
        )

        projected_point = projected[
            best_local_index
        ]

        segment_vector = self.segment_vectors[
            segment_index
        ]

        segment_length = self.segment_lengths[
            segment_index
        ]

        # Continuous distance along track
        progress = (
            self.cumulative_distances[segment_index]
            + projection_t * segment_length
        )

        # Signed lateral displacement
        relative_position = (
            position - projected_point
        )

        lateral_error = (
            segment_vector[0] * relative_position[1]
            - segment_vector[1] * relative_position[0]
        ) / segment_length

        return (
            float(progress),
            float(lateral_error),
            segment_index,
            float(distances[best_local_index])
        )
