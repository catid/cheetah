//go:build !cheetah_custom_cgo

package cheetah

/*
#cgo CFLAGS: -I${SRCDIR}/../../../include
#cgo linux LDFLAGS: -L${SRCDIR}/../../../build -Wl,-rpath,${SRCDIR}/../../../build -lcheetah -lstdc++ -lpthread -lm
#cgo darwin LDFLAGS: -L${SRCDIR}/../../../build -Wl,-rpath,${SRCDIR}/../../../build -lcheetah -lc++ -lpthread
#cgo windows LDFLAGS: -L${SRCDIR}/../../../build -lcheetah -lstdc++
*/
import "C"
