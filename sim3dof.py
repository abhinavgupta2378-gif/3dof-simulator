# 3dof drone simulator (x, z, pitch) - 2D, drone moves in a vertical plane
# run: python sim3dof.py

import numpy as np
import matplotlib.pyplot as plt

# ---- drone constants ----
m = 1.2          # mass kg
I = 0.015        # moment of inertia
L = 0.2          # arm length
g = 9.81
max_T = 15.0     # max thrust per motor (N)
motor_tau = 0.04 # motor lag
drag = 0.15

# ---- sim settings ----
dt = 0.002       # physics step
ctrl_dt = 0.01   # controller runs slower than physics
wind_mean = 1.0
gust_std = 0.8
noise_on = True

np.random.seed(0)

# waypoints (x, z)
waypoints = [(0, 2), (4, 3), (8, 5), (11, 3), (11, 0)]


class PID:
    def __init__(self, kp, ki, kd, lim=2.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.lim = lim
        self.integ = 0
        self.prev = 0
        self.d = 0

    def run(self, err, dt):
        self.integ += err * dt * self.ki
        # clamp so integral doesnt windup
        self.integ = max(-self.lim, min(self.lim, self.integ))
        raw_d = (err - self.prev) / dt
        self.d = 0.7 * self.d + 0.3 * raw_d   # filter the derivative a bit
        self.prev = err
        return self.kp * err + self.integ + self.kd * self.d


def derivs(s, T1c, T2c, wind):
    # s = [x, z, th, vx, vz, w, T1, T2]
    x, z, th, vx, vz, w, T1, T2 = s
    T = T1 + T2
    ax = (-T * np.sin(th) - drag * (vx - wind)) / m
    az = (T * np.cos(th) - drag * vz) / m - g
    if z <= 0 and vz <= 0 and az < 0:   # on the ground
        az = 0
    alpha = L * (T1 - T2) / I
    dT1 = (T1c - T1) / motor_tau
    dT2 = (T2c - T2) / motor_tau
    return np.array([vx, vz, w, ax, az, alpha, dT1, dT2])


def rk4(s, T1c, T2c, wind):
    k1 = derivs(s, T1c, T2c, wind)
    k2 = derivs(s + 0.5 * dt * k1, T1c, T2c, wind)
    k3 = derivs(s + 0.5 * dt * k2, T1c, T2c, wind)
    k4 = derivs(s + dt * k3, T1c, T2c, wind)
    return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def sense(s):
    # fake sensors, just add noise to the real state
    meas = s[:6].copy()
    if noise_on:
        meas += np.random.randn(6) * np.array([0.03, 0.03, 0.007, 0.05, 0.05, 0.014])
    return meas


# controllers
pid_vx = PID(3.0, 0.8, 0.0)
pid_vz = PID(5.0, 2.0, 0.0, lim=3.0)
pid_rate = PID(18.0, 0.0, 0.4)

max_tilt = np.radians(30)


def controller(meas, target):
    x, z, th, vx, vz, w = meas

    # position -> desired velocity (just P)
    vx_des = np.clip(1.2 * (target[0] - x), -4, 4)
    vz_des = np.clip(1.8 * (target[1] - z), -2.5, 2.5)

    # velocity -> desired accel
    ax_des = np.clip(pid_vx.run(vx_des - vx, ctrl_dt), -6, 6)
    az_des = np.clip(pid_vz.run(vz_des - vz, ctrl_dt), -8, 8)

    # accel -> tilt angle and total thrust
    th_des = np.arctan2(-ax_des, g + az_des)
    th_des = np.clip(th_des, -max_tilt, max_tilt)
    T = m * (g + az_des) / max(np.cos(th), 0.5)
    T = np.clip(T, 0, 2 * max_T)

    # tilt angle -> rate -> torque
    w_des = 9.0 * (th_des - th)
    torque = I * pid_rate.run(w_des - w, ctrl_dt)

    # split between the two motors
    T1 = T / 2 + torque / (2 * L)
    T2 = T / 2 - torque / (2 * L)
    return np.clip(T1, 0, max_T), np.clip(T2, 0, max_T), th_des


# ---- main loop ----
s = np.zeros(8)
gust = 0.0
t = 0.0
wp = 0
hold = 0.0
T1c, T2c = m * g / 2, m * g / 2
steps_per_ctrl = int(ctrl_dt / dt)

log = []

while t < 60 and wp < len(waypoints):
    target = waypoints[wp]
    meas = sense(s)

    # reached the waypoint? stay there 1 sec then go to next
    if np.hypot(meas[0] - target[0], meas[1] - target[1]) < 0.25:
        hold += ctrl_dt
        if hold >= 1.0:
            wp += 1
            hold = 0
            if wp == len(waypoints):
                break
    else:
        hold = 0

    T1c, T2c, th_des = controller(meas, waypoints[wp])

    for i in range(steps_per_ctrl):
        # gust (random, correlated over time)
        if noise_on:
            gust += -gust / 1.5 * dt + gust_std * np.sqrt(2 * dt / 1.5) * np.random.randn()
        wind = wind_mean + gust
        s = rk4(s, T1c, T2c, wind)
        if s[1] < 0:
            s[1] = 0
            s[4] = max(s[4], 0)
        t += dt

    log.append([t, *s[:8], waypoints[wp][0], waypoints[wp][1], th_des, wind])

    if abs(s[2]) > 2:
        print("crashed, drone flipped")
        break

log = np.array(log)
t_arr = log[:, 0]
x, z, th = log[:, 1], log[:, 2], log[:, 3]

print("flight time:", round(t_arr[-1], 1), "s")
print("max tilt:", round(np.degrees(np.max(np.abs(th))), 1), "deg")
print("max speed:", round(np.max(np.hypot(log[:, 4], log[:, 5])), 2), "m/s")
print("peak thrust per motor:", round(np.max(log[:, 7:9]), 1), "N")

# save data
np.savetxt("flight_log.csv", log, delimiter=",",
           header="t,x,z,th,vx,vz,w,T1,T2,x_ref,z_ref,th_des,wind", comments="")

# ---- plots ----
wps = np.array(waypoints)
fig, ax = plt.subplots(2, 2, figsize=(11, 7))

ax[0, 0].plot(x, z, label="flown path")
ax[0, 0].plot(wps[:, 0], wps[:, 1], "r--o", label="waypoints")
ax[0, 0].set_title("trajectory")
ax[0, 0].set_xlabel("x (m)")
ax[0, 0].set_ylabel("z (m)")
ax[0, 0].legend()
ax[0, 0].grid(True)

ax[0, 1].plot(t_arr, x, label="x")
ax[0, 1].plot(t_arr, log[:, 9], "--", label="x target")
ax[0, 1].plot(t_arr, z, label="z")
ax[0, 1].plot(t_arr, log[:, 10], "--", label="z target")
ax[0, 1].set_title("position vs time")
ax[0, 1].set_xlabel("time (s)")
ax[0, 1].legend()
ax[0, 1].grid(True)

ax[1, 0].plot(t_arr, np.degrees(th), label="pitch")
ax[1, 0].plot(t_arr, np.degrees(log[:, 11]), "--", label="pitch command")
ax[1, 0].set_title("pitch angle")
ax[1, 0].set_xlabel("time (s)")
ax[1, 0].set_ylabel("deg")
ax[1, 0].legend()
ax[1, 0].grid(True)

ax[1, 1].plot(t_arr, log[:, 7], label="motor 1")
ax[1, 1].plot(t_arr, log[:, 8], label="motor 2")
ax[1, 1].plot(t_arr, log[:, 12], label="wind (m/s)", alpha=0.5)
ax[1, 1].set_title("motor thrust and wind")
ax[1, 1].set_xlabel("time (s)")
ax[1, 1].legend()
ax[1, 1].grid(True)

plt.tight_layout()
plt.savefig("flight_plots.png")
plt.show()
