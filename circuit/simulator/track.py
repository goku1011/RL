import pygame
import math

from config import SCREEN_WIDTH, SCREEN_HEIGHT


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
    # GENERATE DENSE SPLINE
    # ---------------------------------

    def generate_spline(self):

        points = self.waypoints
        n = len(points)

        dense_points = []

        for i in range(n):

            p0 = points[(i - 1) % n]
            p1 = points[i]
            p2 = points[(i + 1) % n]
            p3 = points[(i + 2) % n]

            for j in range(self.samples_per_segment):

                t = j / self.samples_per_segment

                point = self.catmull_rom(
                    p0, p1, p2, p3, t
                )

                dense_points.append(point)

        return dense_points

    # ---------------------------------
    # ARC LENGTH RESAMPLING
    # ---------------------------------

    def resample_points(self, points):

        # Close the curve for distance calculation
        closed_points = points + [points[0]]

        cumulative = [0.0]

        for i in range(1, len(closed_points)):

            p1 = closed_points[i - 1]
            p2 = closed_points[i]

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

            p1 = closed_points[segment]
            p2 = closed_points[segment + 1]

            segment_length = (
                cumulative[segment + 1]
                - cumulative[segment]
            )

            if segment_length <= 1e-9:
                target_distance += self.point_spacing
                continue

            t = (
                target_distance - cumulative[segment]
            ) / segment_length

            x = p1[0] + (p2[0] - p1[0]) * t
            y = p1[1] + (p2[1] - p1[1]) * t

            result.append((x, y))

            target_distance += self.point_spacing

        return result

    # ---------------------------------
    # GENERATE ROAD BOUNDARIES
    # ---------------------------------

    def generate_boundaries(self):

        self.left_boundary = []
        self.right_boundary = []

        n = len(self.centerline)

        for i in range(n):

            previous = self.centerline[(i - 1) % n]
            current = self.centerline[i]
            next_point = self.centerline[(i + 1) % n]

            # Incoming and outgoing directions
            d1x = current[0] - previous[0]
            d1y = current[1] - previous[1]

            d2x = next_point[0] - current[0]
            d2y = next_point[1] - current[1]

            l1 = math.hypot(d1x, d1y)
            l2 = math.hypot(d2x, d2y)

            if l1 < 1e-9 or l2 < 1e-9:
                raise ValueError("Invalid centerline segment")

            d1x /= l1
            d1y /= l1

            d2x /= l2
            d2y /= l2

            # Normals
            n1x, n1y = -d1y, d1x
            n2x, n2y = -d2y, d2x

            # Average normal (miter direction)
            mx = n1x + n2x
            my = n1y + n2y

            mlen = math.hypot(mx, my)

            if mlen < 1e-9:
                mx, my = n1x, n1y
                mlen = 1.0

            mx /= mlen
            my /= mlen

            # Miter length correction
            denominator = mx * n1x + my * n1y

            if abs(denominator) < 0.2:
                offset = self.half_width
            else:
                offset = min(
                    self.half_width / abs(denominator),
                    self.half_width * 2
                )

            # Left boundary
            left = (
                current[0] + mx * offset,
                current[1] + my * offset
            )

            # Right boundary
            right = (
                current[0] - mx * offset,
                current[1] - my * offset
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

        self.road_polygon = (
            self.left_boundary +
            self.right_boundary[::-1]
        )

        self.generate_collision_mask()

    # ---------------------------------
    # COLLISION MASK
    # ---------------------------------

    def generate_collision_mask(self):

        mask_surface = pygame.Surface(
            (SCREEN_WIDTH, SCREEN_HEIGHT),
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

        previous = self.centerline[(index - 1) % n]
        next_point = self.centerline[(index + 1) % n]

        dx = next_point[0] - previous[0]
        dy = next_point[1] - previous[1]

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

        # Road boundaries
        pygame.draw.lines(
            screen,
            (255, 255, 255),
            True,
            self.left_boundary,
            2
        )

        pygame.draw.lines(
            screen,
            (255, 255, 255),
            True,
            self.right_boundary,
            2
        )

        # Centerline
        pygame.draw.lines(
            screen,
            (220, 220, 0),
            True,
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