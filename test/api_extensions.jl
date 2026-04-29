@testitem "rolling" begin
    using YAXArrays, Statistics, DimensionalData

    @testset "1-D mean" begin
        c = YAXArray((Dim{:time}(1:1000),), Float64.(1:1000))
        got = mean(rolling(c; dim=:time, window=24, min_count=1)).data
        expected = [mean(c.data[max(1, i-23):i]) for i in 1:1000]
        @test got ≈ expected
    end

    @testset "1-D std and var (ddof=0 — population)" begin
        c = YAXArray((Dim{:time}(1:1000),), randn(1000))
        gotσ = std(rolling(c; dim=:time, window=24, min_count=24)).data
        gotν = var(rolling(c; dim=:time, window=24, min_count=24)).data
        for i in 24:1000
            @test gotσ[i] ≈ std(c.data[i-23:i]; corrected=false)
            @test gotν[i] ≈ var(c.data[i-23:i]; corrected=false)
        end
    end

    @testset "1-D sum" begin
        c = YAXArray((Dim{:time}(1:100),), Float64.(1:100))
        got = sum(rolling(c; dim=:time, window=10, min_count=10)).data
        for i in 10:100
            @test got[i] ≈ sum(c.data[i-9:i])
        end
        # warm-up positions are NaN
        for i in 1:9
            @test isnan(got[i])
        end
    end

    @testset "2-D cube — only the named dim shrinks" begin
        c = YAXArray((Dim{:time}(1:100), Dim{:sym}(["A","B","C"])), randn(100, 3))
        m = mean(rolling(c; dim=:time, window=10)).data
        @test size(m) == (100, 3)
        for s in 1:3
            @test m[10, s] ≈ mean(c.data[1:10, s])
        end
    end

    @testset "NaN handling and min_count" begin
        xn = randn(100); xn[10] = NaN
        cn = YAXArray((Dim{:time}(1:100),), xn)
        # window=5 covers index 10 from i=10..14
        # min_count = window  → any NaN in the window yields NaN result
        strict = mean(rolling(cn; dim=:time, window=5, min_count=5)).data
        for i in 10:14
            @test isnan(strict[i])
        end

        # min_count = 1 → NaNs are skipped, computed from non-NaN subset
        relaxed = mean(rolling(cn; dim=:time, window=5, min_count=1)).data
        for i in 10:14
            @test !isnan(relaxed[i])
        end
    end

    @testset "argument validation" begin
        c = YAXArray((Dim{:time}(1:10),), randn(10))
        @test_throws ArgumentError rolling(c; dim=:time, window=0)
        @test_throws ArgumentError rolling(c; dim=:time, window=5, min_count=0)
        @test_throws ArgumentError rolling(c; dim=:time, window=5, min_count=10)
        @test_throws ArgumentError rolling(c; dim=:nonexistent, window=5)
    end
end


@testitem "diff and shift" begin
    using YAXArrays, DimensionalData

    @testset "diff: lag-1 on 1-D" begin
        c = YAXArray((Dim{:time}(1:100),), Float64.(1:100))
        d = diff(c; dim=:time, n=1).data
        @test isnan(d[1])
        @test all(d[2:end] .== 1.0)
    end

    @testset "diff: lag-n keeps shape with NaN warm-up" begin
        c = YAXArray((Dim{:time}(1:50),), Float64.(1:50))
        d3 = diff(c; dim=:time, n=3).data
        @test all(isnan, d3[1:3])
        @test all(d3[4:end] .== 3.0)
        @test length(d3) == length(c.data)   # shape preserved
    end

    @testset "diff: n=0 returns input" begin
        c = YAXArray((Dim{:time}(1:10),), Float64.(1:10))
        @test diff(c; dim=:time, n=0) === c
    end

    @testset "diff: 2-D shrinks only the named dim" begin
        c = YAXArray((Dim{:time}(1:50), Dim{:sym}(["A","B"])),
                     Float64.(reshape(1:100, 50, 2)))
        d = diff(c; dim=:time, n=1).data
        @test size(d) == (50, 2)
        @test all(isnan, d[1, :])
        # column A: 1,2,...,50 → diffs 1.0
        @test all(d[2:end, 1] .== 1.0)
        # column B: 51,52,...,100 → diffs 1.0
        @test all(d[2:end, 2] .== 1.0)
    end

    @testset "shift: forward and backward" begin
        c = YAXArray((Dim{:time}(1:10),), Float64.(1:10))

        s_fwd = shift(c; dim=:time, n=2).data
        @test all(isnan, s_fwd[1:2])
        @test s_fwd[3:end] == c.data[1:end-2]

        s_bwd = shift(c; dim=:time, n=-2).data
        @test all(isnan, s_bwd[end-1:end])
        @test s_bwd[1:end-2] == c.data[3:end]
    end

    @testset "shift: n=0 returns input" begin
        c = YAXArray((Dim{:time}(1:10),), Float64.(1:10))
        @test shift(c; dim=:time, n=0) === c
    end

    @testset "diff/shift: argument validation" begin
        c = YAXArray((Dim{:time}(1:10),), Float64.(1:10))
        @test_throws ArgumentError diff(c; dim=:time, n=-1)
        @test_throws ArgumentError diff(c; dim=:nonexistent)
        @test_throws ArgumentError shift(c; dim=:nonexistent)
    end
end


@testitem "Dataset slice broadcasts" begin
    using YAXArrays, DimensionalData

    @testset "Slice on dims that exist in some cubes only" begin
        syms = ["A","B","C","D"]
        c1 = YAXArray((Dim{:time}(1:100), Dim{:sym}(syms)),  randn(100, 4))
        c2 = YAXArray((Dim{:sym}(syms),),                     randn(4))
        ds = Dataset(close=c1, listed_from=c2)

        sub = ds[time = 10..30, sym = At(["A","C"])]
        @test size(sub["close"])       == (21, 2)
        @test size(sub["listed_from"]) == (2,)

        # listed_from has no time dim; time-only slice leaves it alone
        sub2 = ds[time = 10..30]
        @test size(sub2["close"])       == (21, 4)
        @test size(sub2["listed_from"]) == (4,)
    end

    @testset "Per-cube slice equivalence" begin
        syms = ["A","B","C","D"]
        c1 = YAXArray((Dim{:time}(1:100), Dim{:sym}(syms)),  randn(100, 4))
        c2 = YAXArray((Dim{:sym}(syms),),                     randn(4))
        ds = Dataset(close=c1, listed_from=c2)

        sub = ds[time = 10..30, sym = At(["A","C"])]
        @test sub["close"].data       == c1[time=10..30, sym=At(["A","C"])].data
        @test sub["listed_from"].data == c2[sym=At(["A","C"])].data
    end
end


@testitem "load alias" begin
    using YAXArrays

    # `load` is an alias for `readcubedata`. The xarray-style spelling
    # makes it easier to port `.load()` calls between languages.
    @testset "single cube" begin
        c = YAXArray((Dim{:time}(1:10),), Float64.(1:10))
        @test load(c) === readcubedata(c) || load(c) == readcubedata(c)
        @test load(c).data == c.data
    end

    @testset "Dataset" begin
        c1 = YAXArray((Dim{:time}(1:10), Dim{:sym}(["A","B"])), randn(10, 2))
        c2 = YAXArray((Dim{:sym}(["A","B"]),), randn(2))
        ds = Dataset(close=c1, listed_from=c2)
        loaded = load(ds)
        @test loaded isa Dataset
        @test loaded["close"].data       == c1.data
        @test loaded["listed_from"].data == c2.data
    end
end
