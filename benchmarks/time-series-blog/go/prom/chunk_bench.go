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

	"github.com/prometheus/prometheus/tsdb/chunkenc"
)

const (
	chunkLen = 65536
	winStart = 10000
	winEnd   = 10655
	promCap  = 120
)

func loadCol(csvPath, colName string) ([]int64, []float64) {
	f, err := os.Open(csvPath)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	r := csv.NewReader(f)
	hdr, _ := r.Read()
	tsCol, valCol := -1, -1
	for i, h := range hdr {
		if h == "timestamp_ms" {
			tsCol = i
		} else if h == colName {
			valCol = i
		}
	}
	ts := make([]int64, 0, chunkLen)
	vals := make([]float64, 0, chunkLen)
	for len(vals) < chunkLen {
		rec, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(err)
		}
		t, _ := strconv.ParseInt(rec[tsCol], 10, 64)
		v, _ := strconv.ParseFloat(rec[valCol], 64)
		ts = append(ts, t)
		vals = append(vals, v)
	}
	return ts, vals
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
		ds, pct, "prometheus_xor", times[50], last)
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
	for _, d := range datasets {
		ts, vals := loadCol(filepath.Join(base, d[0]+".csv"), d[1])
		var chunks []*chunkenc.XORChunk
		for i := 0; i < len(vals); i += promCap {
			end := i + promCap
			if end > len(vals) {
				end = len(vals)
			}
			c := chunkenc.NewXORChunk()
			app, _ := c.Appender()
			for j := i; j < end; j++ {
				app.Append(0, ts[j], vals[j])
			}
			chunks = append(chunks, c)
		}
		bench(d[0], "100%", func() float64 {
			sum := 0.0
			var it chunkenc.Iterator
			for _, c := range chunks {
				it = c.Iterator(it)
				for it.Next() == chunkenc.ValFloat {
					_, v := it.At()
					sum += v
				}
			}
			return sum
		})
		bench(d[0], "1%", func() float64 {
			sum := 0.0
			var it chunkenc.Iterator
			fc := winStart / promCap
			lc := (winEnd - 1) / promCap
			for ci := fc; ci <= lc; ci++ {
				row := ci * promCap
				it = chunks[ci].Iterator(it)
				for it.Next() == chunkenc.ValFloat {
					_, v := it.At()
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
