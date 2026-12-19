// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "nanousd/spline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace nanousd {

namespace {

// ------------------------------------------------------------
// Segment math (§7.4.2.4.2, §12.5.3)
// ------------------------------------------------------------
//
// Each segment runs from knots[i] (left) to knots[i+1] (right). The
// segment's interpolation mode lives on knots[i].nextInterpolationMode:
//   None   — value block across the segment; Evaluate returns nullopt
//   Held   — constant knots[i].value across the segment
//   Linear — lerp from knots[i].value at t_i to knots[i+1].preValue at t_{i+1}
//   Curve  — cubic Bezier or Hermite (per spline.curveType) with the
//            two knots' tangents
//
// `preValue` is the left-limit value at a knot (§12.5.3.3). The right
// endpoint of a segment therefore uses knots[i+1].preValue — this is
// what preserves dual-valued (discontinuous) behaviour at a knot.

double BezierScalar(double u, double p0, double p1, double p2, double p3) {
    const double um = 1.0 - u;
    return um*um*um*p0 + 3.0*um*um*u*p1 + 3.0*um*u*u*p2 + u*u*u*p3;
}

// Find the zero of the time cubic in [0,1]. Cardano's formula matches
// OpenUSD Ts on near-vertical segments where tiny changes to the time
// polynomial noticeably alter the evaluated value.
double SolveBezierU(double t0, double t1, double t2, double t3) {
    const double a = -t0 + 3*t1 - 3*t2 + t3;
    const double b = 3*t0 - 6*t1 + 3*t2;
    const double c = 3*t1 - 3*t0;
    constexpr double eps = 1e-10;
    auto closer = [](double x, double y) {
        return std::abs(x - 0.5) <= std::abs(y - 0.5) ? x : y;
    };
    if (std::abs(a) <= eps) {
        if (std::abs(b) <= eps) return std::abs(c) <= eps ? 0 : -t0 / c;
        const double root = std::sqrt(std::max(0., c*c - 4*b*t0));
        return closer((-c - root)/(2*b), (-c + root)/(2*b));
    }
    // Substitute u = x - B/3 to obtain x^3 + 3*p*x + 2*q = 0.
    const double B = b/a, C = c/a, D = t0/a;
    const double p = ((3*C - B*B)/3)/3;
    const double q = (2*B*B*B - 9*B*C + 27*D)/54;
    const double det = q*q + p*p*p;
    if (det > 0) {
        const double r = std::sqrt(det);
        return std::cbrt(r - q) - std::cbrt(r + q) - B/3;
    }
    if (det == 0) {
        const double r = std::cbrt(q);
        return closer(-2*r - B/3, r - B/3);
    }
    const double r = std::sqrt(-p*p*p);
    const double angle = std::acos(std::clamp(-q/r, -1., 1.));
    const double tau = 2 * std::acos(-1.);
    const double radius = 2 * std::cbrt(r);
    auto root = [&](int i) { return radius * std::cos((angle + i*tau) / 3) - B/3; };
    return closer(closer(root(0), root(1)), root(2));
}

// Overlapping handles can still trace monotone time. Only shorten a
// regressive pair. The limiting cubic has a double root of T'(u).
// Use the width ratio and tolerances from the OpenUSD Ts keep-ratio
// rule (pxr/base/ts/regressionPreventer.cpp).
void LimitWidths(double span, double& left, double& right) {
    if (left <= span && right <= span) return;
    constexpr double readMargin = 1e-6, writeMargin = 1e-5;
    const double a = left / span + readMargin;
    const double b = right / span + readMargin;
    if (a*a + a*b + b*b - 2*(a+b) + 1 <= 0) return;
    if (std::min(left, right) < readMargin * span) {
        if (left > right) left = span * (1 - writeMargin);
        else right = span * (1 - writeMargin);
        return;
    }
    const double ratio = std::min(left, right) / std::max(left, right);
    const double scale = (1 + std::sqrt(ratio) + ratio) / (1 + ratio + ratio*ratio);
    const double longer = (scale - writeMargin) * span;
    const double shorter = (ratio * scale - writeMargin) * span;
    const bool leftLonger = left > right;
    left = leftLonger ? longer : shorter;
    right = leftLonger ? shorter : longer;
}

double EvaluateBezierSegment(const SplineKnot& a, const SplineKnot& b,
                              double time) {
    const double dt = b.time - a.time;
    if (dt <= 0.0) return a.value;
    double postW = a.postTangentWidth;
    double preW = b.preTangentWidth;
    LimitWidths(dt, postW, preW);

    const double v0 = a.value;
    const double v3 = b.preValue;
    const double v1 = v0 + a.postTangentSlope * postW;
    const double v2 = v3 - b.preTangentSlope  * preW;

    // Center the four control times on the query before evaluating them.
    const double u = std::clamp(SolveBezierU(a.time - time, a.time + postW - time,
                                             b.time - preW - time, b.time - time), 0., 1.);
    return BezierScalar(u, v0, v1, v2, v3);
}

// --- Cubic Hermite --------------------------------------------------
//
// Parameterised directly by u = (t - t_i) / (t_{i+1} - t_i). Tangent
// basis per the standard cubic Hermite form; slopes are dv/dt, so
// value-space tangents are Δt * slope.
double EvaluateHermiteSegment(const SplineKnot& a, const SplineKnot& b,
                               double time) {
    const double dt = b.time - a.time;
    if (dt == 0.0) return a.value;  // degenerate (shouldn't happen)
    const double u  = (time - a.time) / dt;
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double h00 =  2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 =        u3 - 2.0 * u2 + u;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 =        u3 -       u2;
    return h00 * a.value
         + h10 * dt * a.postTangentSlope
         + h01 * b.preValue
         + h11 * dt * b.preTangentSlope;
}

// ------------------------------------------------------------
// In-range evaluation: `time` is assumed to lie in
// [knots.front().time, knots.back().time]. Returns nullopt only for
// `none` interp segments.
// ------------------------------------------------------------

std::optional<double> SampleSegment(CurveType type, const SplineKnot& a,
                                    const SplineKnot& b, double time) {
    if (time == b.time && a.nextInterpolationMode != InterpolationMode::None)
        return a.nextInterpolationMode == InterpolationMode::Held ? a.value : b.preValue;
    switch (a.nextInterpolationMode) {
    case InterpolationMode::None:
        return std::nullopt;
    case InterpolationMode::Held:
        return a.value;
    case InterpolationMode::Linear: {
        const double dt = b.time - a.time;
        if (dt == 0.0) return a.value;
        const double u = (time - a.time) / dt;
        return a.value + (b.preValue - a.value) * u;
    }
    case InterpolationMode::Curve:
        if (type == CurveType::Hermite) {
            return EvaluateHermiteSegment(a, b, time);
        }
        return EvaluateBezierSegment(a, b, time);
    }
    return std::nullopt;
}

// An inner loop echoes [protoStart, protoEnd), including a final copy
// of the first knot. Resolve extrapolation against this expanded range
// before looking up the two bracketing knots. Never allocate the echoes.
class CurveView {
    using Knots = std::vector<SplineKnot>;
    using Iter = Knots::const_iterator;
    const Spline& s;
    const Knots& knots;
    const LoopParameters& loop;
    const double span;
    Iter proto;
    double begin = 0, end = 0;

    Iter Lower(double time) const {
        return std::lower_bound(knots.begin(), knots.end(), time,
            [](const SplineKnot& k, double t) { return k.time < t; });
    }

    SplineKnot Echo(const SplineKnot& source, double iteration) const {
        SplineKnot k = source;
        k.time += iteration * span;
        k.value += iteration * loop.valueOffset;
        k.preValue += iteration * loop.valueOffset;
        return k;
    }

    std::optional<double> InRange(double time, bool left) const {
        const bool looping = proto != knots.end();
        if (looping && time >= begin && time <= end && !(left && time == begin)) {
            const double copy = std::floor((time - loop.protoStart) / span);
            const double t = std::clamp(time - copy * span, loop.protoStart, loop.protoEnd);
            const double offset = copy * loop.valueOffset;
            if (left && t == loop.protoStart) return proto->preValue + offset;
            auto right = Lower(t);
            if (right == knots.end() || right->time >= loop.protoEnd) {
                auto value = SampleSegment(s.curveType, *(Lower(loop.protoEnd) - 1),
                                           Echo(*proto, 1), t);
                if (value) *value += offset;
                return value;
            }
            if (right <= proto || (right->time == t && !left)) {
                if (right->nextInterpolationMode == InterpolationMode::None)
                    return std::nullopt;
                return right->value + offset;
            }
            auto value = SampleSegment(s.curveType, *(right - 1), *right, t);
            if (value) *value += offset;
            return value;
        }

        auto right = Lower(time);
        if (looping && time <= begin && (right == knots.end() || right->time >= begin)) {
            const auto first = Echo(*proto, -double(loop.numPreLoops));
            if (right == knots.begin()) return first.preValue;
            return SampleSegment(s.curveType, *(right - 1), first, time);
        }
        if (right == knots.end()) return knots.back().value;
        if (right->time == time && !left) {
            if (right + 1 != knots.end() &&
                right->nextInterpolationMode == InterpolationMode::None) return std::nullopt;
            return right->value;
        }
        if (right == knots.begin()) return right->preValue;
        if (looping && time > end && (right - 1)->time <= end)
            return SampleSegment(s.curveType, Echo(*proto, loop.numPostLoops + 1.0), *right, time);
        return SampleSegment(s.curveType, *(right - 1), *right, time);
    }

    double EdgeSlope(bool pre, const SplineKnot& edge, bool echoed) const {
        if (edge.IsDual()) return 0;
        SplineKnot adjacent;
        if (echoed && pre) {
            const double n = -double(loop.numPreLoops);
            adjacent = (proto + 1 != knots.end() && (proto + 1)->time < loop.protoEnd)
                ? Echo(*(proto + 1), n) : Echo(*proto, n + 1);
        } else if (echoed) {
            adjacent = Echo(*(Lower(loop.protoEnd) - 1), loop.numPostLoops);
        } else {
            if (knots.size() < 2) return 0;
            adjacent = pre ? knots[1] : knots[knots.size() - 2];
        }
        const auto& a = pre ? edge : adjacent;
        const auto& b = pre ? adjacent : edge;
        if (a.nextInterpolationMode == InterpolationMode::Curve)
            return pre ? a.postTangentSlope : b.preTangentSlope;
        if (a.nextInterpolationMode == InterpolationMode::Linear && b.time > a.time)
            return (b.preValue - a.value) / (b.time - a.time);
        return 0;
    }

public:
    explicit CurveView(const Spline& curve)
        : s(curve), knots(s.knots), loop(s.loopParameters),
          span(loop.protoEnd - loop.protoStart), proto(knots.end()) {
        if (!(span > 0) || !std::isfinite(span) || loop.numPreLoops < 0 ||
            loop.numPostLoops < 0 || (!loop.numPreLoops && !loop.numPostLoops)) return;
        auto it = Lower(loop.protoStart);
        if (it == knots.end() || it->time != loop.protoStart) return;
        proto = it;
        begin = loop.protoStart - loop.numPreLoops * span;
        end = loop.protoEnd + loop.numPostLoops * span;
    }

    std::optional<double> Evaluate(double time) const {
        const bool echoFirst = proto != knots.end() && begin < knots.front().time;
        const bool echoLast = proto != knots.end() && end > knots.back().time;
        const double start = echoFirst ? begin : knots.front().time;
        const double finish = echoLast ? end : knots.back().time;
        if (time >= start && time < finish) return InRange(time, false);

        const bool pre = time < start;
        const auto mode = pre ? s.preExtrapolationMode : s.postExtrapolationMode;
        auto first = echoFirst ? Echo(*proto, -double(loop.numPreLoops)) : knots.front();
        auto last = echoLast ? Echo(*proto, loop.numPostLoops + 1.0) : knots.back();
        const auto& edge = pre ? first : last;
        const double value = pre ? edge.preValue : edge.value;
        if (mode == ExtrapolationMode::LoopReset || mode == ExtrapolationMode::LoopRepeat ||
            mode == ExtrapolationMode::LoopOscillate) {
            const auto& boundary = pre ? s.preLoopBoundary : s.postLoopBoundary;
            if (boundary) {
                auto it = Lower(*boundary);
                if (it == knots.end() || it->time != *boundary) return std::nullopt;
                (pre ? last : first) = *it;
            }
            const double period = last.time - first.time;
            if (!(period > 0)) return value;
            const double n = std::floor((time - first.time) / period);
            const bool mirror = mode == ExtrapolationMode::LoopOscillate &&
                                std::fmod(std::abs(n), 2.0) == 1;
            const double t = time - n * period;
            auto sample = InRange(mirror ? last.time - (t - first.time) : t, mirror);
            if (sample && mode == ExtrapolationMode::LoopRepeat) {
                *sample += n * (pre ? last.preValue - first.preValue : last.value - first.value);
            }
            return sample;
        }
        if (proto != knots.end() && time == end) return InRange(time, false);
        if (mode == ExtrapolationMode::None) return std::nullopt;
        if (mode == ExtrapolationMode::Held) return value;
        const double slope = mode == ExtrapolationMode::Linear
            ? EdgeSlope(pre, edge, pre ? echoFirst : echoLast)
            : (pre ? s.preExtrapolationSlope : s.postExtrapolationSlope);
        return value + slope * (time - edge.time);
    }
};

} // anonymous namespace

std::optional<Value> EvaluateSpline(const Spline& spline, double time) {
    if (spline.knots.empty() || !std::isfinite(time)) return std::nullopt;
    auto value = CurveView(spline).Evaluate(time);
    if (!value) return std::nullopt;
    return Value(*value);
}

Dictionary BakeSplineToTimeSamples(const Spline& spline,
                                    const std::vector<double>& sampleTimes) {
    Dictionary out;
    char buf[64];
    for (double t : sampleTimes) {
        auto v = EvaluateSpline(spline, t);
        if (!v) continue;
        std::snprintf(buf, sizeof(buf), "%s", std::to_string(t).c_str());
        out[buf] = std::move(*v);
    }
    return out;
}

} // namespace nanousd
