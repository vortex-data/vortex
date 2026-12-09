// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package main

import (
	"encoding/csv"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"time"

	"github.com/VictoriaMetrics/VictoriaMetrics/lib/decimal"
	"github.com/VictoriaMetrics/VictoriaMetrics/lib/encoding"
)

const (
	chunkLen = 65536
	winStart = 10000
	winEnd   = 10655
	blockCap = 8192
)

type vmBlock struct {
	data  []byte
	mt    encoding.MarshalType
	first int64
	scale int16
	count int
}

func loadCol(csvPath, colName string) []float64 {
	f, err := os.Open(csvPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	r := csv.NewReader(f)
	hdr, _ := r.Read()
	valCol := -1
	for i, h := range hdr {
		if h == colName {
			valCol = i
		}
	}
	vals := make([]float64, 0, chunkLen)
	for len(vals) < chunkLen {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(err)
		}
		v, _ := strconv.ParseFloat(rec[valCol], 64)
		vals = append(vals, v)
	}
	return vals
}

func bench(ds, pct string, fn func() float64) {
	var last float64
	for i := 0; i < 10; i++ {
		last = fn()
	}
	times := make([]float64, 100)
	for i := 0; i < 100; i++ {
		t0 := time.Now()
		last = fn()
		times[i] = float64(time.Since(t0).Nanoseconds()) / 1000.0
	}
	sort.Float64s(times)
	fmt.Printf("ds=%-14s pct=%-4s engine=%-24s median_us=%8.2f sum=%.4f\n",
		ds, pct, "victoriametrics", times[50], last)
}

func main() {
	base := os.Getenv("DATA_DIR")
	if base == "" {
		base = "../../data"
	}
	datasets := [][2]string{
		{"air_quality", "temp"},
		{"crypto_1s", "close"},
		{"taxi_ts", "trip_distance"},
		{"devops_tsbs", "cpu_util_pct"},
	}
	var intBuf []int64
	var f64Buf []float64
	for _, d := range datasets {
		vals := loadCol(filepath.Join(base, d[0]+".csv"), d[1])
		var blocks []vmBlock
		for i := 0; i < len(vals); i += blockCap {
			end := i + blockCap
			if end > len(vals) {
				end = len(vals)
			}
			slice := vals[i:end]
			scaled, scale := decimal.AppendFloatToDecimal(nil, slice)
			data, mt, first := encoding.MarshalValues(nil, scaled, 64)
			cp := make([]byte, len(data))
			copy(cp, data)
			blocks = append(blocks, vmBlock{data: cp, mt: mt, first: first, scale: scale, count: len(slice)})
		}
		bench(d[0], "100%", func() float64 {
			sum := 0.0
			for _, b := range blocks {
				var err error
				intBuf, err = encoding.UnmarshalValues(intBuf[:0], b.data, b.mt, b.first, b.count)
				if err != nil {
					panic(err)
				}
				f64Buf = decimal.AppendDecimalToFloat(f64Buf[:0], intBuf, b.scale)
				for _, v := range f64Buf {
					sum += v
				}
			}
			return sum
		})
		bench(d[0], "1%", func() float64 {
			sum := 0.0
			fb := winStart / blockCap
			lb := (winEnd - 1) / blockCap
			for bi := fb; bi <= lb; bi++ {
				b := blocks[bi]
				row := bi * blockCap
				var err error
				intBuf, err = encoding.UnmarshalValues(intBuf[:0], b.data, b.mt, b.first, b.count)
				if err != nil {
					panic(err)
				}
				f64Buf = decimal.AppendDecimalToFloat(f64Buf[:0], intBuf, b.scale)
				for _, v := range f64Buf {
					if row >= winStart && row < winEnd {
						sum += v
					}
					row++
				}
			}
			return sum
		})
	}
}
