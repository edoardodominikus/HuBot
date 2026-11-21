/* Capability and format queries only. This program never starts streaming. */
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s /dev/v4l/by-path/...\n", argv[0]); return 2; }
    int failed = 0;
    for (int a = 1; a < argc; a++) {
        printf("DEVICE %s\n", argv[a]);
        int fd = open(argv[a], O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd < 0) { perror("open"); failed = 1; continue; }
        struct v4l2_capability cap = {0};
        if (ioctl(fd, VIDIOC_QUERYCAP, &cap)) { perror("QUERYCAP"); close(fd); failed = 1; continue; }
        unsigned caps = cap.capabilities & V4L2_CAP_DEVICE_CAPS ? cap.device_caps : cap.capabilities;
        printf("card=%s driver=%s bus=%s capabilities=0x%x capture=%d metadata=%d streaming=%d\n",
            cap.card, cap.driver, cap.bus_info, caps, !!(caps & V4L2_CAP_VIDEO_CAPTURE),
            !!(caps & V4L2_CAP_META_CAPTURE), !!(caps & V4L2_CAP_STREAMING));
        if (!(caps & V4L2_CAP_VIDEO_CAPTURE)) { close(fd); continue; }
        struct v4l2_fmtdesc fmt = {.type = V4L2_BUF_TYPE_VIDEO_CAPTURE};
        for (fmt.index = 0; ; fmt.index++) {
            if (ioctl(fd, VIDIOC_ENUM_FMT, &fmt)) { if (errno != EINVAL) { perror("ENUM_FMT"); failed=1; } break; }
            printf("  format=%.4s description=%s\n", (char *)&fmt.pixelformat, fmt.description);
            struct v4l2_frmsizeenum sz = {.pixel_format = fmt.pixelformat};
            for (sz.index = 0; ; sz.index++) {
                if (ioctl(fd, VIDIOC_ENUM_FRAMESIZES, &sz)) { if (errno != EINVAL) { perror("ENUM_FRAMESIZES"); failed=1; } break; }
                if (sz.type != V4L2_FRMSIZE_TYPE_DISCRETE) {
                    printf("    variable size %ux%u to %ux%u\n", sz.stepwise.min_width, sz.stepwise.min_height, sz.stepwise.max_width, sz.stepwise.max_height);
                    continue;
                }
                printf("    %ux%u fps:", sz.discrete.width, sz.discrete.height);
                struct v4l2_frmivalenum iv = {.pixel_format=fmt.pixelformat, .width=sz.discrete.width, .height=sz.discrete.height};
                for (iv.index=0; ; iv.index++) {
                    if (ioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &iv)) { if (errno != EINVAL) { perror("ENUM_FRAMEINTERVALS"); failed=1; } break; }
                    if (iv.type == V4L2_FRMIVAL_TYPE_DISCRETE && iv.discrete.numerator)
                        printf(" %.3f", (double)iv.discrete.denominator / iv.discrete.numerator);
                    else { printf(" variable"); break; }
                }
                printf("\n");
            }
        }
        close(fd);
    }
    return failed;
}
